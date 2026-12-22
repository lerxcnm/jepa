"""Train the history-conditioned JEPA-planner SmolLM2 mouth in two phases.

Phase 1: SmolLM2 frozen, train only the 16-token prefix projector on clean
         Oracle latents with zero noise; select best val NLL checkpoint.
Phase 2: attach LoRA (r=8, alpha=16) to attention/MLP projections, resume the
         best Phase 1 projector, and fine-tune projector+LoRA with calibrated
         Stage 2 Gaussian noise (std from stage2_metrics val noise_std).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch

from .data import cosine_schedule_with_warmup
from .real_data import read_jsonl
from .real_planner_common import (
    HIST_SYSTEM_TOKENS,
    HIST_TOKENS,
    HIST_TURNS,
    PLANNER_LLM,
    TARGET_MAX_TOKENS,
    SmolPlannerMouth,
    batch_planner,
    history_ids,
    history_mean_latents,
    save_planner_checkpoint,
    stage3_input,
    stage3_input_dim,
    target_ids,
)

FROZEN_ARTIFACTS = (
    "model_config.json",
    "stage1_metrics.json",
    "stage2_metrics.json",
    "projector.pt",
    "vq.pt",
    "policy.pt",
    "policy_metrics.json",
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def link_frozen_artifacts(run: Path, source: Path) -> None:
    run.mkdir(parents=True, exist_ok=True)
    source = source.resolve()
    for name in FROZEN_ARTIFACTS:
        dst = run / name
        if dst.exists() or dst.is_symlink():
            continue
        if not (source / name).exists():
            raise FileNotFoundError(f"missing frozen artifact {source / name}")
        dst.symlink_to(source / name)
    log(f"run dir {run} linked frozen Stage 1/2 artifacts from {source}")


@torch.no_grad()
def val_nll(mouth: SmolPlannerMouth, hist_lists: list[list[int]], tgt_lists: list[list[int]],
            z: torch.Tensor, device: torch.device, batch_size: int, pad_id: int) -> dict[str, float]:
    was = mouth.training
    mouth.eval()
    n = len(hist_lists)
    order = sorted(range(n), key=lambda i: len(hist_lists[i]) + len(tgt_lists[i]))
    total = 0.0
    ntok = 0
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        hi, hm, ti, tl, tm = batch_planner(hist_lists, tgt_lists, pad_id, device, indices=idx)
        zz = z[idx].float().to(device)
        loss_sum, cnt = mouth.nll(zz, hi, hm, ti, tl, tm)
        total += loss_sum
        ntok += cnt
    if was:
        mouth.train()
    nll = total / max(1, ntok)
    return {"token_nll": nll, "perplexity": math.exp(min(nll, 20.0)), "tokens": ntok}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, default=Path("runs/real_pt_planner"))
    p.add_argument("--frozen-source", type=Path, default=Path("runs/real_pt_d128"))
    p.add_argument("--latent-dir", type=Path, default=Path("data/real/latents"))
    p.add_argument("--device", default="auto")
    p.add_argument("--phase", type=int, choices=(1, 2), required=True)
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--n-prefix", type=int, default=16)
    p.add_argument("--latent-source", choices=("oracle", "predicted"), default="oracle",
                   help="Training latents: clean oracle target_mean or frozen Stage 2 predicted latent")
    p.add_argument("--latent-centering", choices=("raw", "history-mean", "dual"), default="raw",
                   help="raw: z; history-mean: z-mean(history latents); dual: concat(z, z-mean(history latents))")
    p.add_argument("--tag", type=str, default="", help="Optional output tag; avoids overwriting default phase files")
    p.add_argument("--zero-anchor-prefix", action="store_true",
                   help="Project prefix as MLP(z)-MLP(0) so zero latent maps to exact zero soft prefix tokens")
    p.add_argument("--zero-anchor-sigma", type=float, default=0.0,
                   help="If >0 with --zero-anchor-prefix, use smooth gate exp(-||z||^2/sigma^2) on MLP(0)")
    p.add_argument("--hist-turns", type=int, default=HIST_TURNS)
    p.add_argument("--hist-tokens", type=int, default=HIST_TOKENS)
    p.add_argument("--target-max", type=int, default=TARGET_MAX_TOKENS)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--micro-batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--proj-lr", type=float, default=1e-3)
    p.add_argument("--lora-lr", type=float, default=5e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--noise-std", type=float, default=None,
                   help="Gaussian latent noise std; defaults 0 for phase 1 and val noise_std for phase 2")
    p.add_argument("--val-nll-batch", type=int, default=4)
    p.add_argument("--val-limit", type=int, default=0, help="Debug only: use first N val examples; 0 = all")
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--max-steps", type=int, default=0, help="Debug/smoke only; 0 = full epoch schedule")
    p.add_argument("--log-every", type=int, default=50, help="optimizer steps between log lines")
    args = p.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(args.run)
    link_frozen_artifacts(run, Path(args.frozen_source))
    data = Path(args.data)
    latent_dir = Path(args.latent_dir)

    stage2 = json.loads((run / "stage2_metrics.json").read_text())
    calibrated_std = float(stage2["val"]["noise_std"])
    if args.noise_std is None:
        noise_std = 0.0 if args.phase == 1 else calibrated_std
    else:
        noise_std = float(args.noise_std)
    if args.phase == 1 and noise_std != 0.0:
        log(f"WARNING: phase 1 requested with nonzero noise_std={noise_std}")
    if args.phase == 2 and not args.init_from:
        default_init = run / "planner_phase1_best.pt"
        if not default_init.exists():
            raise FileNotFoundError(f"phase 2 needs --init-from or existing {default_init}")
        args.init_from = str(default_init)
        log(f"phase 2 using default init checkpoint {args.init_from}")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(PLANNER_LLM)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    pad_id = int(tok.pad_token_id)
    log("tokenizing raw dialogue history and targets")
    t0 = time.time()
    train_recs = read_jsonl(data / "npc_train_views.jsonl")
    val_recs = read_jsonl(data / "npc_val_views.jsonl")
    hist_train = [history_ids(r, tok, args.hist_tokens, args.hist_turns) for r in train_recs]
    tgt_train = [target_ids(r, tok, args.target_max) for r in train_recs]
    hist_val = [history_ids(r, tok, args.hist_tokens, args.hist_turns) for r in val_recs]
    tgt_val = [target_ids(r, tok, args.target_max) for r in val_recs]
    hl = [len(x) for x in hist_train]
    tl = [len(x) for x in tgt_train]
    token_stats = {
        "n_train": len(train_recs), "n_val": len(val_recs),
        "hist_mean": sum(hl) / len(hl), "hist_max": max(hl),
        "target_mean": sum(tl) / len(tl), "target_max": max(tl),
        "total_mean": sum(h + t for h, t in zip(hl, tl)) / len(hl),
        "total_max": max(h + t for h, t in zip(hl, tl)),
        "tokenize_s": time.time() - t0,
    }
    log(f"tokenized: hist mean/max={token_stats['hist_mean']:.1f}/{token_stats['hist_max']} "
        f"target mean/max={token_stats['target_mean']:.1f}/{token_stats['target_max']} "
        f"total mean/max={token_stats['total_mean']:.1f}/{token_stats['total_max']}")

    train_lat = torch.load(latent_dir / "train.pt", map_location="cpu", weights_only=False)
    val_lat = torch.load(latent_dir / "val.pt", map_location="cpu", weights_only=False)
    z_train = train_lat["target_mean"].float()
    z_val = val_lat["target_mean"].float()
    if args.latent_source == "predicted":
        from .config import ModelConfig
        from .real_model import RealVQModel

        vcfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
        s2cfg = json.loads((run / "stage2_metrics.json").read_text())["config"]
        vq = RealVQModel(
            vcfg, num_codes=int(s2cfg["num_codes"]), max_history=int(s2cfg["history"]),
            predictor_dim=int(s2cfg["predictor_dim"]),
        ).to(device)
        vq.load_state_dict(torch.load(run / "vq.pt", map_location=device, weights_only=True))
        vq.eval()
        preds = []
        with torch.no_grad():
            for s0 in range(0, len(z_train), 2048):
                sl = slice(s0, min(s0 + 2048, len(z_train)))
                zp = train_lat["z_prev"][sl].float().to(device)
                zn = z_train[sl].to(device)
                h = vq.idm(zp, zn)
                k = torch.cdist(h, vq.codebook, p=2).square().argmin(dim=-1)
                pr = vq.predictor(
                    train_lat["hist_latents"][sl].float().to(device),
                    train_lat["hist_roles"][sl].long().to(device),
                    train_lat["hist_valid"][sl].bool().to(device),
                    vq.codebook[k],
                ).float().cpu()
                preds.append(pr)
        z_train = torch.cat(preds)
        del vq
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        log(f"loaded predicted training latents: norm mean={z_train.norm(dim=-1).mean():.3f} "
            f"meanvec={z_train.mean(0).norm():.3f}")
    z_train = z_train  # raw training latent (oracle or Stage 2 predicted)
    hmean_train = history_mean_latents(train_lat["hist_latents"], train_lat["hist_valid"])
    hmean_val = history_mean_latents(val_lat["hist_latents"], val_lat["hist_valid"])
    if args.latent_centering == "raw":
        hmean_train = None
        hmean_val = None
    z_val_input = stage3_input(z_val, hmean_val, args.latent_centering)
    z_train_input = stage3_input(z_train, hmean_train, args.latent_centering)
    log(f"stage3 latent mode={args.latent_centering} input_dim={z_train_input.shape[-1]} "
        f"train norm={z_train_input.norm(dim=-1).mean():.3f} "
        f"meanvec={z_train_input.mean(0).norm():.3f}; val norm={z_val_input.norm(dim=-1).mean():.3f} "
        f"meanvec={z_val_input.mean(0).norm():.3f}")
    del z_train_input
    if args.val_limit:
        hist_val = hist_val[: args.val_limit]
        tgt_val = tgt_val[: args.val_limit]
        z_val_input = z_val_input[: args.val_limit]
        if hmean_val is not None:
            hmean_val = hmean_val[: args.val_limit]
        log(f"DEBUG val_limit={args.val_limit}")
    planner_dim = stage3_input_dim(args.state_dim, args.latent_centering)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    lora_r = args.lora_r if args.phase == 2 else 0
    mouth = SmolPlannerMouth(
        state_dim=planner_dim, n_prefix=args.n_prefix,
        lora_r=lora_r, lora_alpha=args.lora_alpha,
        zero_anchor_prefix=args.zero_anchor_prefix,
        zero_anchor_sigma=args.zero_anchor_sigma,
    ).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        mouth.projector.load_state_dict(ck["projector"])
        if args.phase == 2 and ck.get("lora"):
            missing, unexpected = mouth.llm.load_state_dict(ck["lora"], strict=False)
            missing_lora = [k for k in missing if k.endswith(".A") or k.endswith(".B")]
            if missing_lora:
                raise RuntimeError(f"LoRA keys missing from {args.init_from}: {missing_lora[:4]}")
        log(f"initialized from {args.init_from}")

    mouth.freeze_base()
    if args.phase == 1:
        for p in mouth.projector.parameters():
            p.requires_grad_(True)
    else:
        for p in mouth.projector.parameters():
            p.requires_grad_(True)
        for p in mouth.lora_params():
            p.requires_grad_(True)
    mouth.enable_gradient_checkpointing()
    mouth.train()
    mouth.llm.train()
    mouth.projector.train()

    proj_params = [p for p in mouth.projector.parameters() if p.requires_grad]
    lora_params = [p for p in mouth.lora_params() if p.requires_grad] if args.phase == 2 else []
    trainable_params = proj_params + lora_params
    n_proj = sum(p.numel() for p in mouth.projector.parameters())
    n_lora = sum(p.numel() for p in mouth.lora_params())
    n_llm = sum(p.numel() for p in mouth.llm.parameters())
    groups = [{"params": proj_params, "lr": args.proj_lr, "weight_decay": 0.01}]
    if lora_params:
        groups.append({"params": lora_params, "lr": args.lora_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)

    rng = random.Random(args.seed + 1)
    history = []
    best = float("inf")
    best_epoch = 0
    default_tag = f"phase{args.phase}"
    out_tag = args.tag or default_tag
    prefix = f"planner_p{args.phase}" if not args.tag else f"planner_{args.tag}"
    metrics_path = run / (f"planner_phase{args.phase}_metrics.json" if not args.tag else f"planner_{args.tag}_metrics.json")
    best_name = f"planner_phase{args.phase}_best.pt" if not args.tag else f"planner_{args.tag}_best.pt"
    update_decoder = args.tag == ""
    opt_step = 0
    stop = False
    effective_batch = args.micro_batch * args.grad_accum
    active_chunk = args.micro_batch
    steps_per_epoch = math.ceil(len(hist_train) / effective_batch)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.03))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, warmup))
    log(f"phase {args.phase}: llm={n_llm:,} projector={n_proj:,} lora={n_lora:,} "
        f"trainable={sum(p.numel() for p in trainable_params):,} n_prefix={args.n_prefix} lora_r={lora_r} "
        f"noise_std={noise_std:.4f} epochs={args.epochs} micro_batch={args.micro_batch} "
        f"grad_accum={args.grad_accum} effective_batch={effective_batch} steps/epoch={steps_per_epoch} "
        f"total_opt_steps={total_steps} proj_lr={args.proj_lr} lora_lr={args.lora_lr} "
        f"hist_turns={args.hist_turns} hist_tokens={args.hist_tokens}")
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        log(f"GPU memory before training: free={free/1e9:.2f}GB total={total/1e9:.2f}GB")

    for epoch in range(1, args.epochs + 1):
        mouth.train()
        mouth.llm.train()
        mouth.projector.train()
        order = list(range(len(hist_train)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(hist_train[i]) + len(tgt_train[i]) + rng.random() * 24.0)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_groups = 0
        t_epoch = time.time()
        t_log = t_epoch
        for s in range(0, len(order), effective_batch):
            group = order[s : s + effective_batch]
            z_full_raw = z_train[group].float().to(device)
            if noise_std > 0:
                z_full_raw = z_full_raw + torch.randn_like(z_full_raw) * noise_std
            hm_full = hmean_train[group].to(device) if hmean_train is not None else None
            z_full = stage3_input(z_full_raw, hm_full, args.latent_centering)
            chunk_size = min(active_chunk, len(group))
            while True:
                opt.zero_grad(set_to_none=True)
                positions = list(range(0, len(group), chunk_size))
                try:
                    group_loss = 0.0
                    for pos in positions:
                        sub_pos = list(range(pos, min(pos + chunk_size, len(group))))
                        idxs = [group[p] for p in sub_pos]
                        hi, hm, ti, tl, tm = batch_planner(hist_train, tgt_train, pad_id, device, indices=idxs)
                        z = z_full[sub_pos]
                        loss = mouth(z, hi, hm, ti, tl, tm) / len(positions)
                        loss.backward()
                        group_loss += float(loss.detach().item())
                    break
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    opt.zero_grad(set_to_none=True)
                    for p in trainable_params:
                        p.grad = None
                    torch.cuda.empty_cache()
                    if chunk_size <= 1:
                        raise
                    new_chunk = max(1, chunk_size // 2)
                    log(f"  CUDA OOM at epoch {epoch} step {opt_step + 1}; reducing micro-batch {chunk_size} -> {new_chunk}")
                    active_chunk = new_chunk
                    chunk_size = min(active_chunk, len(group))
            loss_sum += group_loss
            n_groups += 1
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1
            if opt_step % args.log_every == 0:
                now = time.time()
                lrs = sched.get_last_lr()
                log(f"  epoch {epoch} opt_step {opt_step}/{total_steps} "
                    f"samples {min(s + effective_batch, len(order))}/{len(order)} "
                    f"loss={loss_sum / max(1, n_groups):.4f} lr={lrs[0]:.2e} "
                    f"dt_log={now - t_log:.0f}s elapsed={now - t_epoch:.0f}s chunk={active_chunk}")
                t_log = now
            if args.max_steps and opt_step >= args.max_steps:
                stop = True
                break
        avg_loss = loss_sum / max(1, n_groups)
        t_val = time.time()
        vn = val_nll(mouth, hist_val, tgt_val, z_val_input, device, args.val_nll_batch, pad_id)
        mouth.train(); mouth.llm.train(); mouth.projector.train()
        row = {
            "epoch": epoch,
            "opt_steps": opt_step,
            "train_ce": avg_loss,
            "val_nll": vn["token_nll"],
            "val_ppl": vn["perplexity"],
            "val_tokens": vn["tokens"],
            "epoch_time_s": t_val - t_epoch,
            "val_nll_time_s": time.time() - t_val,
            "lr": sched.get_last_lr()[0],
        }
        history.append(row)
        ckpt_path = run / f"{prefix}_epoch{epoch}.pt"
        cfg_payload = {
            "phase": args.phase,
            "n_prefix": args.n_prefix,
            "state_dim": planner_dim,
            "latent_centering": args.latent_centering,
            "zero_anchor_prefix": bool(args.zero_anchor_prefix),
            "zero_anchor_sigma": float(args.zero_anchor_sigma),
            "lora_r": lora_r,
            "lora_alpha": args.lora_alpha,
            "hist_turns": args.hist_turns,
            "hist_tokens": args.hist_tokens,
            "target_max": args.target_max,
        }
        save_planner_checkpoint(ckpt_path, mouth, cfg_payload, {"epoch": epoch, "val_nll": vn["token_nll"]})
        log(f"Epoch {epoch}/{args.epochs} train_ce={avg_loss:.4f} val_nll={vn['token_nll']:.4f} "
            f"val_ppl={vn['perplexity']:.2f} time={t_val - t_epoch:.0f}s")
        if vn["token_nll"] < best:
            best = vn["token_nll"]
            best_epoch = epoch
            best_path = run / best_name
            shutil.copyfile(ckpt_path, best_path)
            if update_decoder:
                shutil.copyfile(ckpt_path, run / "planner_decoder.pt")
            log(f"  new best val NLL={best:.4f} -> {best_path}" + (" and planner_decoder.pt" if update_decoder else ""))
        metrics = {
            "phase": args.phase,
            "tag": args.tag or None,
            "latent_source": args.latent_source,
            "latent_centering": args.latent_centering,
            "planner_input_dim": planner_dim,
            "best_epoch": best_epoch,
            "best_val_nll": best,
            "calibrated_noise_std": calibrated_std,
            "noise_std": noise_std,
            "parameter_counts": {
                "llm_base": n_llm, "projector": n_proj, "lora": n_lora,
                "trainable_this_phase": sum(p.numel() for p in trainable_params),
            },
            "token_stats": token_stats,
            "config": vars(args),
            "history": history,
        }
        metrics_path.write_text(json.dumps(metrics, indent=2, default=str))
        if stop:
            log(f"stopped early at max_steps={args.max_steps}")
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    log(f"phase {args.phase} done: best val NLL={best:.4f} epoch={best_epoch}; metrics={metrics_path}")


if __name__ == "__main__":
    main()
