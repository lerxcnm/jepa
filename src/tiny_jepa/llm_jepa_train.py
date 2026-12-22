"""Paired SmolLM2-135M training: plain CE baseline (A) vs LLM-JEPA (B).

Both runs use identical data, LoRA r=16, optimizer, schedule, batch size and
epoch budget. Run B adds 4 special [PRED] tokens (trainable pred_embedding),
computes z_pred from [history + PREDx4], z_target from the target view
(randomlessly original / DE-back / FR-back, stop-gradient), and optimizes
L_CE + lambda * (1 - cosine(z_pred, z_target)).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .llm_jepa_common import (
    HIST_TOKENS,
    HIST_TURNS,
    TARGET_MAX_TOKENS,
    attach_lora,
    batch_planner,
    batch_views,
    build_base_model,
    eval_target_nll,
    history_ids,
    lora_params,
    mean_pool_hidden,
    save_jepa_checkpoint,
    target_ids,
    target_selected_loss,
    target_view_ids,
)
from .real_data import read_jsonl


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-tag", choices=("plain", "jepa"), required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data/real"))
    p.add_argument("--out", type=Path, default=Path("runs/llm_jepa"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--lambda-jepa", type=float, default=0.5)
    p.add_argument("--hist-turns", type=int, default=HIST_TURNS)
    p.add_argument("--hist-tokens", type=int, default=HIST_TOKENS)
    p.add_argument("--target-max", type=int, default=TARGET_MAX_TOKENS)
    p.add_argument("--val-nll-batch", type=int, default=8)
    p.add_argument("--val-limit", type=int, default=0, help="Debug only")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run_dir = Path(args.out) / args.run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    jepa = args.run_tag == "jepa"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    t0 = time.time()
    tok, model, pred_ids = build_base_model(device, jepa=jepa)
    n_layers = attach_lora(model, r=args.lora_r, alpha=args.lora_alpha)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    pred_embedding = None
    if jepa:
        pred_embedding = torch.nn.Parameter(
            torch.randn(4, model.config.hidden_size, device=device, dtype=torch.float32) * 0.02
        )
        pred_embedding.requires_grad_(True)
    trainable = lora_params(model) + ([pred_embedding] if pred_embedding is not None else [])
    n_lora = sum(q.numel() for q in lora_params(model))
    n_pred = pred_embedding.numel() if pred_embedding is not None else 0
    log(f"run={args.run_tag} jepa={jepa} lora_layers={n_layers} lora_params={n_lora:,} pred_params={n_pred:,} "
        f"pred_ids={pred_ids} total_trainable={sum(q.numel() for q in trainable):,}")

    records_train = read_jsonl(Path(args.data_dir) / "npc_train_views.jsonl")
    records_val = read_jsonl(Path(args.data_dir) / "npc_val_views.jsonl")
    if args.val_limit:
        records_val = records_val[: args.val_limit]
    hist_train = [history_ids(r, tok, args.hist_tokens, args.hist_turns) for r in records_train]
    tgt_train = [target_ids(r["target"], tok, args.target_max) for r in records_train]
    views_train = None
    if jepa:
        views_train = [
            [target_view_ids(r, tok, vi, args.target_max) for vi in range(3)]
            for r in records_train
        ]
    hist_val = [history_ids(r, tok, args.hist_tokens, args.hist_turns) for r in records_val]
    tgt_val = [target_ids(r["target"], tok, args.target_max) for r in records_val]
    hl = [len(x) for x in hist_train]
    tl = [len(x) for x in tgt_train]
    token_stats = {
        "n_train": len(records_train), "n_val": len(records_val),
        "hist_mean": sum(hl) / len(hl), "hist_max": max(hl),
        "target_mean": sum(tl) / len(tl), "target_max": max(tl),
        "total_mean": sum(h + t for h, t in zip(hl, tl)) / len(hl),
        "total_max": max(h + t for h, t in zip(hl, tl)),
        "tokenize_s": time.time() - t0,
    }
    log(f"tokenized: hist mean/max={token_stats['hist_mean']:.1f}/{token_stats['hist_max']} "
        f"target mean/max={token_stats['target_mean']:.1f}/{token_stats['target_max']} "
        f"total mean/max={token_stats['total_mean']:.1f}/{token_stats['total_max']}")

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    effective_batch = args.micro_batch * args.grad_accum
    steps_per_epoch = math.ceil(len(hist_train) / effective_batch)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.03))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / warmup if s < warmup else
        0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(1, total_steps - warmup)))
    ))
    pad_id = int(tok.pad_token_id)
    rng = random.Random(args.seed + 1)
    history = []
    opt_step = 0
    stop = False
    log(f"training: epochs={args.epochs} micro_batch={args.micro_batch} grad_accum={args.grad_accum} "
        f"eff_batch={effective_batch} steps/epoch={steps_per_epoch} lora_r={args.lora_r} "
        f"lora_alpha={args.lora_alpha} lr={args.lr} lambda_jepa={args.lambda_jepa if jepa else 0.0}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        if pred_embedding is not None:
            pred_embedding.requires_grad_(True)
        order = list(range(len(hist_train)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(hist_train[i]) + len(tgt_train[i]) + rng.random() * 24.0)
        opt.zero_grad(set_to_none=True)
        ce_sum = jepa_sum = 0.0
        n_micro = 0
        acc = 0
        te = time.time()
        tl_log = te
        for s in range(0, len(order), args.micro_batch):
            idx = order[s : s + args.micro_batch]
            hi, hm, ti, tl, tm = batch_planner(hist_train, tgt_train, pad_id, device, indices=idx)
            if jepa:
                # View 2: stop-gradient target / paraphrase view (random original/DE-back/FR-back).
                view_idx = [rng.randrange(3) for _ in idx]
                view_seq = [views_train[i][vi] for i, vi in zip(idx, view_idx)]
                vi_ids, vi_mask = batch_views(view_seq, pad_id, device)
                model.eval()
                with torch.no_grad():
                    z_target = mean_pool_hidden(model, vi_ids, vi_mask).float()
                model.train()
                # CE forward on standard history+target (no PRED tokens).
                loss_ce = target_selected_loss(model, hi, hm, ti, tl)
                # View 1: context + 4 trainable PRED tokens -> z_pred.
                emb = model.get_input_embeddings()
                dtype = emb.weight.dtype
                h_emb = emb(hi).to(dtype)
                p_emb = pred_embedding.unsqueeze(0).expand(len(idx), -1, -1).to(dtype=dtype)
                v1_inputs = torch.cat([h_emb, p_emb], dim=1)
                v1_mask = torch.cat([hm, torch.ones((len(idx), 4), dtype=torch.long, device=device)], dim=1)
                out1 = model.model(inputs_embeds=v1_inputs, attention_mask=v1_mask, use_cache=False)
                z_pred = out1.last_hidden_state[:, -4:, :].float().mean(dim=1)
                loss_jepa = 1.0 - F.cosine_similarity(z_pred, z_target.detach(), dim=-1).mean()
                loss = loss_ce + args.lambda_jepa * loss_jepa
                loss_sum = loss_ce.detach()
                jval = loss_jepa.detach()
            else:
                loss = target_selected_loss(model, hi, hm, ti, tl)
                loss_sum = loss.detach()
                jval = None
            (loss / args.grad_accum).backward()
            ce_sum += float(loss_sum.item())
            if jval is not None:
                jepa_sum += float(jval.item())
            n_micro += 1
            acc += 1
            if acc >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
                opt_step += 1
                if opt_step % args.log_every == 0:
                    now = time.time()
                    extra = f" jepa={jepa_sum / max(1, n_micro):.4f}" if jepa else ""
                    log(f"  epoch {epoch} step {opt_step}/{steps_per_epoch*args.epochs} "
                        f"micro {n_micro}/{len(order)} ce={ce_sum/max(1,n_micro):.4f}{extra} "
                        f"lr={sched.get_last_lr()[0]:.2e} elapsed={now-te:.0f}s dt={now-tl_log:.0f}s")
                    tl_log = now
                if args.max_steps and opt_step >= args.max_steps:
                    stop = True
                    break
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_step += 1
        train_ce = ce_sum / max(1, n_micro)
        train_jepa = jepa_sum / max(1, n_micro) if jepa else None
        vt0 = time.time()
        vn = eval_target_nll(model, hist_val, tgt_val, pad_id, device, batch_size=args.val_nll_batch)
        row = {
            "epoch": epoch, "train_ce": train_ce,
            "train_jepa_loss": train_jepa,
            "val_nll": vn["token_nll"], "val_ppl": vn["perplexity"], "val_tokens": vn["tokens"],
            "epoch_time_s": time.time() - te, "val_time_s": time.time() - vt0,
            "opt_steps": opt_step,
        }
        history.append(row)
        log(f"Epoch {epoch}/{args.epochs} train_ce={train_ce:.4f}"
            + (f" jepa={train_jepa:.4f}" if jepa else "")
            + f" val_nll={vn['token_nll']:.4f} val_ppl={vn['perplexity']:.2f} "
              f"time={row['epoch_time_s']:.0f}s")
        cfg = {
            "run_tag": args.run_tag, "jepa": jepa, "lora_r": args.lora_r, "lora_alpha": args.lora_alpha,
            "lambda_jepa": args.lambda_jepa if jepa else 0.0,
            "hist_turns": args.hist_turns, "hist_tokens": args.hist_tokens, "target_max": args.target_max,
            "max_new_tokens_note": "inference uses standard SmolLM2 without [PRED] tokens",
        }
        save_jepa_checkpoint(run_dir / f"epoch{epoch}.pt", model, args.run_tag, pred_embedding, cfg)
        save_jepa_checkpoint(run_dir / "final.pt", model, args.run_tag, pred_embedding, cfg)
        metrics = {
            "run_tag": args.run_tag, "jepa": jepa,
            "param_counts": {
                "lora": n_lora, "pred_embedding": n_pred,
                "trainable": sum(q.numel() for q in trainable),
            },
            "token_stats": token_stats,
            "history": history,
            "config": vars(args),
        }
        (run_dir / "train_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
        if stop:
            log(f"stopped at max_steps={args.max_steps}")
            break
    log(f"done run={args.run_tag} final val_nll={history[-1]['val_nll']:.4f} -> {run_dir/'final.pt'}")


if __name__ == "__main__":
    main()
