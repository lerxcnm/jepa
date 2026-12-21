"""Train the real-text Text-JEPA stack (Stage 1 InfoNCE, Stage 2 VQ/history, policy, decoder)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .data import cosine_schedule_with_warmup, make_optimizer, pad_encoded
from .model import Decoder, Encoder, count_parameters
from .real_data import ID_TO_ROLE, ROLE_ASSISTANT, ROLE_TO_ID, ROLE_USER, RealTokenizer, read_jsonl
from .real_model import RealPolicy, RealVQModel
from .train import multi_positive_infonce


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_config(vocab_size: int, state_dim: int, max_input_len: int, max_target_len: int) -> ModelConfig:
    return ModelConfig(
        vocab_size=vocab_size, d_model=512, n_heads=8, enc_layers=8, dec_layers=10,
        pred_layers=4, state_dim=state_dim, pred_heads=4, ffn_mult=4, memory_tokens=4,
        dropout=0.0, max_input_len=max_input_len, max_target_len=max_target_len,
        grad_checkpoint=True, projector_l2_normalize=True,
    )


def save_ckpt(path: Path, model: torch.nn.Module) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load_ckpt(path: Path, model: torch.nn.Module, device: torch.device) -> None:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))


# ---------------------------------------------------------------------------
# Stage 1: assistant-turn views via multi-positive InfoNCE
# ---------------------------------------------------------------------------


def _record_sort_len(r: dict[str, Any]) -> int:
    return len(r["system"]) + max(len(v) for v in r["views"]) + len(r["target"])


def stage1_batch(records: list[dict[str, Any]], idxs: list[int], tok: RealTokenizer, max_len: int, device: torch.device):
    seqs: list[list[int]] = []
    for i in idxs:
        r = records[i]
        for v in r["views"]:
            seqs.append(tok.encode_conditioned(r["system"], v or r["target"], max_len))
    ids, mask = pad_encoded(seqs, tok.pad_id, device)
    return ids, mask


def stage1_val_loss(encoder: Encoder, records: list[dict[str, Any]], tok: RealTokenizer, args, device: torch.device, amp: bool) -> float:
    encoder.eval()
    total = 0.0
    n = 0
    bs = args.s1_batch_targets
    order = sorted(range(len(records)), key=lambda i: _record_sort_len(records[i]))
    with torch.no_grad():
        for s in range(0, len(order), bs):
            idxs = order[s : s + bs]
            if len(idxs) < 2:
                continue
            ids, mask = stage1_batch(records, idxs, tok, args.max_input_len, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                z = encoder(ids, mask).float()
            loss = multi_positive_infonce(z.view(len(idxs), 3, -1), list(range(len(idxs))), args.infonce_temp)
            total += float(loss.item()) * len(idxs)
            n += len(idxs)
    encoder.train()
    return total / max(1, n)


def train_stage1(records: list[dict[str, Any]], val_records: list[dict[str, Any]], tok: RealTokenizer, args, device: torch.device) -> None:
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    cfg = model_config(len(tok), args.state_dim, args.max_input_len, args.max_target_len)
    set_seed(args.seed)
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    encoder = Encoder(cfg).to(device)
    log(f"Stage1 real: train={len(records)} val={len(val_records)} vocab={len(tok)} params={count_parameters(encoder):,} batch_targets={args.s1_batch_targets}")
    opt = make_optimizer(encoder.parameters(), args.s1_lr, args.s1_wd)
    steps = len(records) // args.s1_batch_targets
    total_steps = steps * args.s1_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * 0.05))))
    rng = random.Random(args.seed + 1)
    history = []
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    for epoch in range(1, args.s1_epochs + 1):
        encoder.train()
        epoch_order = list(range(len(records)))
        rng.shuffle(epoch_order)
        # Length-bucketed batches with jitter: system prompts create large
        # padding spikes if mixed randomly with short turns.
        epoch_order.sort(key=lambda i: _record_sort_len(records[i]) + rng.random() * 600)
        total_loss = 0.0
        nb = 0
        for s in range(0, steps * args.s1_batch_targets, args.s1_batch_targets):
            idxs = epoch_order[s : s + args.s1_batch_targets]
            ids, mask = stage1_batch(records, idxs, tok, args.max_input_len, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                z = encoder(ids, mask).float()
            loss = multi_positive_infonce(z.view(len(idxs), 3, -1), list(range(len(idxs))), args.infonce_temp)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            nb += 1
        val = stage1_val_loss(encoder, val_records, tok, args, device, amp)
        row = {"epoch": epoch, "train_infonce": total_loss / nb, "val_infonce": val, "lr": sched.get_last_lr()[0]}
        history.append(row)
        if val < best_val:
            best_val = val
            best_epoch = epoch
            best_state = copy.deepcopy(encoder.state_dict())
        log(f"  epoch {epoch:02d}/{args.s1_epochs} train={row['train_infonce']:.4f} val={val:.4f} lr={row['lr']:.2e}")
    encoder.load_state_dict(best_state)
    save_ckpt(run / "encoder.pt", encoder)
    (run / "model_config.json").write_text(json.dumps(cfg.__dict__, indent=2))
    (run / "stage1_metrics.json").write_text(json.dumps({
        "config": cfg.__dict__, "history": history, "best_epoch": best_epoch, "best_val_infonce": best_val,
    }, indent=2))
    log(f"saved encoder.pt (best val={best_val:.4f} epoch={best_epoch})")


# ---------------------------------------------------------------------------
# Latent cache
# ---------------------------------------------------------------------------


def encode_real_texts(encoder: Encoder, tok: RealTokenizer, keys: list[tuple[str, str]], max_len: int, device: torch.device, batch_size: int = 128) -> torch.Tensor:
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    d = encoder.cfg.state_dim
    out = torch.empty((len(keys), d), dtype=torch.float32)
    order = sorted(range(len(keys)), key=lambda i: len(keys[i][0]) // 4 + len(keys[i][1]))
    encoder.eval()
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idxs = order[s : s + batch_size]
            seqs = [tok.encode_conditioned(keys[i][0], keys[i][1], max_len) for i in idxs]
            ids, mask = pad_encoded(seqs, tok.pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                z = encoder(ids, mask).float()
            out[idxs] = z.cpu()
    return out


def precompute_latents(args, tok: RealTokenizer, device: torch.device) -> None:
    run = Path(args.run)
    data_dir = Path(args.data)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    encoder = Encoder(cfg).to(device)
    load_ckpt(run / "encoder.pt", encoder, device)
    encoder.eval()
    splits = {"train": "npc_train_views.jsonl", "val": "npc_val_views.jsonl", "ood": "limarp_ood_views.jsonl"}
    records_by = {sp: read_jsonl(data_dir / fn) for sp, fn in splits.items()}
    # Unique (system, text) conditions across target views and history turns.
    keys: list[tuple[str, str]] = []
    key_to_i: dict[tuple[str, str], int] = {}
    def add_key(system: str, text: str) -> None:
        k = (system, text)
        if k not in key_to_i:
            key_to_i[k] = len(keys)
            keys.append(k)
    for rows in records_by.values():
        for r in rows:
            for v in r["views"]:
                add_key(r["system"], v or r["target"])
            for h in r["history"]:
                add_key(r["system"], h["text"])
    log(f"latent cache: unique encoder inputs={len(keys):,}")
    lat_all = encode_real_texts(encoder, tok, keys, args.max_input_len, device, batch_size=args.latent_batch_size)
    H = args.history
    out_dir = data_dir / "latents"
    out_dir.mkdir(parents=True, exist_ok=True)
    for sp, rows in records_by.items():
        n = len(rows)
        tv = torch.stack([torch.stack([lat_all[key_to_i[(r["system"], v or r["target"])]] for v in r["views"]]) for r in rows]).float() if n else torch.empty((0, 3, cfg.state_dim))
        target_mean = tv.mean(dim=1)
        hist = torch.zeros((n, H, cfg.state_dim), dtype=torch.float32)
        roles = torch.zeros((n, H), dtype=torch.long)
        valid = torch.zeros((n, H), dtype=torch.bool)
        for i, r in enumerate(rows):
            hs = r["history"][-H:]
            for j, h in enumerate(hs):
                pos = H - len(hs) + j
                hist[i, pos] = lat_all[key_to_i[(r["system"], h["text"])]]
                roles[i, pos] = 0 if h["role"] == "user" else 1
                valid[i, pos] = True
        cache = {
            "target_views": tv, "target_mean": target_mean, "target_orig": tv[:, 0],
            "hist_latents": hist, "hist_roles": roles, "hist_valid": valid,
            "z_prev": hist[:, -1], "rec_indices": torch.arange(n),
        }
        torch.save(cache, out_dir / f"{sp}.pt")
        log(f"  cached {sp}: n={n} hist_valid_mean={valid.float().sum(-1).mean().item():.2f}")
    (out_dir / "meta.json").write_text(json.dumps({"splits": {k: len(v) for k, v in records_by.items()}, "history": H, "state_dim": cfg.state_dim}, indent=2))


# ---------------------------------------------------------------------------
# Stage 2: VQ-IDM + causal history predictor (no labels, SIGReg off)
# ---------------------------------------------------------------------------


def _batch_latents(cache: dict[str, torch.Tensor], idx: torch.Tensor, device: torch.device):
    return (
        cache["hist_latents"][idx].to(device),
        cache["hist_roles"][idx].to(device),
        cache["hist_valid"][idx].to(device),
        cache["z_prev"][idx].to(device),
        cache["target_mean"][idx].to(device),
    )


@torch.no_grad()
def inspect_vq(model: RealVQModel, cache: dict[str, torch.Tensor], device: torch.device, batch_size: int = 512) -> dict[str, Any]:
    model.eval()
    l1s = mses = coss = 0.0
    n = 0
    counts = torch.zeros(model.num_codes, dtype=torch.long)
    for s in range(0, len(cache["target_mean"]), batch_size):
        idx = torch.arange(s, min(s + batch_size, len(cache["target_mean"])))
        states, roles, valid, z_prev, z_next = _batch_latents(cache, idx, device)
        h = model.idm(z_prev, z_next)
        k = torch.cdist(h, model.codebook, p=2).square().argmin(dim=-1)
        code_vec = model.codebook[k]
        pred = model.predictor(states, roles, valid, code_vec)
        l1s += float(F.smooth_l1_loss(pred, z_next, reduction="sum").item())
        mses += float(F.mse_loss(pred, z_next, reduction="sum").item())
        coss += float(F.cosine_similarity(pred, z_next, dim=-1).sum().item())
        counts += torch.bincount(k.cpu(), minlength=model.num_codes)
        n += len(idx)
    p = counts.float() / counts.sum().clamp_min(1)
    active = int((counts > 0).sum().item())
    ppl = float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()) if n else 0.0
    mse = mses / max(1, n * model.state_dim)
    return {
        "smooth_l1": l1s / max(1, n * model.state_dim), "mse": mse,
        "cosine": coss / max(1, n), "active_codes": active, "code_perplexity": ppl,
        "code_counts": counts.tolist(), "noise_std": math.sqrt(max(mse, 0.0)),
        "n": n,
    }


def train_stage2(args, device: torch.device) -> None:
    run = Path(args.run)
    data_dir = Path(args.data)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    set_seed(args.seed + 2)
    train = torch.load(data_dir / "latents/train.pt", map_location="cpu", weights_only=False)
    val = torch.load(data_dir / "latents/val.pt", map_location="cpu", weights_only=False)
    vq = RealVQModel(cfg, num_codes=args.num_codes, max_history=args.history, predictor_dim=args.predictor_dim).to(device)
    log(
        f"Stage2 real: VQ K={args.num_codes} state={cfg.state_dim} history={args.history} "
        f"idm={count_parameters(vq.idm):,} predictor={count_parameters(vq.predictor):,} codebook={vq.codebook.numel():,}"
    )
    # Initialize codebook from K initial IDM outputs of the first batch (not labels).
    idx0 = torch.arange(min(args.s2_batch, len(train["target_mean"])))
    states, roles, valid, z_prev, z_next = _batch_latents(train, idx0, device)
    with torch.no_grad():
        h0 = vq.idm(z_prev, z_next)
        perm = torch.randperm(len(h0), device=device)[: args.num_codes]
        vq.codebook.copy_(h0[perm])
    opt = torch.optim.AdamW([
        {"params": vq.idm.parameters(), "lr": args.s2_lr, "weight_decay": 0.01},
        {"params": vq.predictor.parameters(), "lr": args.s2_lr, "weight_decay": 0.01},
        {"params": [vq.codebook], "lr": args.s2_lr, "weight_decay": 0.0},
    ])
    steps = math.ceil(len(train["target_mean"]) / args.s2_batch)
    total = steps * args.s2_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total, max(1, int(total * 0.05))))
    rng = random.Random(args.seed + 3)
    dead = torch.zeros(args.num_codes, dtype=torch.long)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    for epoch in range(1, args.s2_epochs + 1):
        vq.train()
        order = list(range(len(train["target_mean"])))
        rng.shuffle(order)
        sums = {"pred": 0.0, "commit": 0.0, "cb": 0.0, "loss": 0.0}
        nb = 0
        for s in range(0, len(order), args.s2_batch):
            idx = torch.tensor(order[s : s + args.s2_batch], dtype=torch.long)
            states, roles, valid, z_prev, z_next = _batch_latents(train, idx, device)
            pred, k, h, chosen = vq(states, roles, valid, z_prev, z_next)
            pred_loss = F.smooth_l1_loss(pred, z_next, beta=1.0)
            commit = F.mse_loss(h, chosen.detach())
            cb = F.mse_loss(chosen, h.detach())
            loss = pred_loss + 0.25 * commit + 0.25 * cb
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(vq.idm.parameters()) + list(vq.predictor.parameters()) + [vq.codebook], 1.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                used = torch.bincount(k.detach(), minlength=args.num_codes).cpu()
                dead = torch.where(used > 0, torch.zeros_like(dead), dead + 1)
                for code_id in (dead > args.revive_patience).nonzero(as_tuple=False).flatten().tolist():
                    donor = int(torch.randint(0, h.shape[0], ()).item())
                    vq.codebook[code_id].copy_(h[donor].detach())
                    dead[code_id] = 0
            sums["pred"] += float(pred_loss.item())
            sums["commit"] += float(commit.item())
            sums["cb"] += float(cb.item())
            sums["loss"] += float(loss.item())
            nb += 1
        val_info = inspect_vq(vq, val, device)
        row = {"epoch": epoch, "train_pred": sums["pred"] / nb, "train_commit": sums["commit"] / nb,
               "train_cb": sums["cb"] / nb, "val_smooth_l1": val_info["smooth_l1"],
               "val_cosine": val_info["cosine"], "val_active": val_info["active_codes"], "val_ppl": val_info["code_perplexity"]}
        history.append(row)
        if val_info["smooth_l1"] < best_val:
            best_val = val_info["smooth_l1"]
            best_epoch = epoch
            best_state = copy.deepcopy(vq.state_dict())
        if epoch == 1 or epoch % 5 == 0 or epoch == args.s2_epochs:
            log(f"  epoch {epoch:02d}/{args.s2_epochs} pred={row['train_pred']:.4f} val_l1={row['val_smooth_l1']:.4f} "
                f"cos={row['val_cosine']:.3f} active={row['val_active']}/{args.num_codes} ppl={row['val_ppl']:.2f}")
    vq.load_state_dict(best_state)
    val_info = inspect_vq(vq, val, device)
    save_ckpt(run / "vq.pt", vq)
    meta = {"best_epoch": best_epoch, "val": val_info, "history": history, "config": {
        "num_codes": args.num_codes, "history": args.history, "predictor_dim": args.predictor_dim,
        "epochs": args.s2_epochs, "batch": args.s2_batch, "lr": args.s2_lr,
    }}
    (run / "stage2_metrics.json").write_text(json.dumps(meta, indent=2))
    log(f"saved vq.pt (best val_l1={best_val:.4f} epoch={best_epoch})")


# ---------------------------------------------------------------------------
# Stage 2b: policy over frozen VQ codes
# ---------------------------------------------------------------------------


@torch.no_grad()
def infer_codes_for_cache(vq: RealVQModel, cache: dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    out = []
    for s in range(0, len(cache["target_mean"]), 1024):
        idx = torch.arange(s, min(s + 1024, len(cache["target_mean"])))
        z_prev = cache["z_prev"][idx].to(device)
        z_next = cache["target_mean"][idx].to(device)
        out.append(vq.infer_codes(z_prev, z_next).cpu())
    return torch.cat(out) if out else torch.empty(0, dtype=torch.long)


def train_policy(args, device: torch.device) -> None:
    run = Path(args.run)
    data_dir = Path(args.data)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    vq = RealVQModel(cfg, num_codes=args.num_codes, max_history=args.history, predictor_dim=args.predictor_dim).to(device)
    load_ckpt(run / "vq.pt", vq, device)
    vq.eval()
    for p in vq.parameters():
        p.requires_grad_(False)
    train = torch.load(data_dir / "latents/train.pt", map_location="cpu", weights_only=False)
    val = torch.load(data_dir / "latents/val.pt", map_location="cpu", weights_only=False)
    k_train = infer_codes_for_cache(vq, train, device)
    k_val = infer_codes_for_cache(vq, val, device)
    set_seed(args.seed + 4)
    policy = RealPolicy(cfg, num_codes=args.num_codes, max_history=args.history, d_model=args.policy_dim, n_layers=args.policy_layers).to(device)
    log(f"Policy real: params={count_parameters(policy):,} train={len(k_train)} val={len(k_val)}")
    opt = torch.optim.AdamW(policy.parameters(), lr=args.p_lr, weight_decay=0.01)
    steps = math.ceil(len(k_train) / args.p_batch)
    total = steps * args.p_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total, max(1, int(total * 0.05))))
    rng = random.Random(args.seed + 5)
    best_val = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    for epoch in range(1, args.p_epochs + 1):
        policy.train()
        order = list(range(len(k_train)))
        rng.shuffle(order)
        tot = 0.0
        nb = 0
        for s in range(0, len(order), args.p_batch):
            idx = torch.tensor(order[s : s + args.p_batch], dtype=torch.long)
            states = train["hist_latents"][idx].to(device)
            roles = train["hist_roles"][idx].to(device)
            valid = train["hist_valid"][idx].to(device)
            target = k_train[idx].to(device)
            logits = policy(states, roles, valid)
            loss = F.cross_entropy(logits, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        policy.eval()
        v_ce = 0.0
        v_n = 0
        with torch.no_grad():
            for s in range(0, len(k_val), 512):
                idx = torch.arange(s, min(s + 512, len(k_val)))
                logits = policy(val["hist_latents"][idx].to(device), val["hist_roles"][idx].to(device), val["hist_valid"][idx].to(device))
                v_ce += float(F.cross_entropy(logits, k_val[idx].to(device), reduction="sum").item())
                v_n += len(idx)
        v_ce /= max(1, v_n)
        if v_ce < best_val:
            best_val = v_ce
            best_epoch = epoch
            best_state = copy.deepcopy(policy.state_dict())
        history.append({"epoch": epoch, "train_ce": tot / nb, "val_ce": v_ce})
        if epoch == 1 or epoch % 10 == 0 or epoch == args.p_epochs:
            log(f"  epoch {epoch:02d}/{args.p_epochs} train_ce={tot/nb:.4f} val_ce={v_ce:.4f}")
    policy.load_state_dict(best_state)
    save_ckpt(run / "policy.pt", policy)
    (run / "policy_metrics.json").write_text(json.dumps({"best_epoch": best_epoch, "best_val_ce": best_val, "history": history,
                                                         "params": count_parameters(policy),
                                                         "target_health_train": {"active": int((torch.bincount(k_train, minlength=args.num_codes) > 0).sum())},
                                                         "config": {"num_codes": args.num_codes, "history": args.history, "policy_dim": args.policy_dim,
                                                                    "policy_layers": args.policy_layers, "epochs": args.p_epochs, "batch": args.p_batch, "lr": args.p_lr}}, indent=2))
    log(f"saved policy.pt (best val CE={best_val:.4f} epoch={best_epoch})")


# ---------------------------------------------------------------------------
# Stage 3: decoder on calibrated target latents
# ---------------------------------------------------------------------------


def make_decoder_batch(seqs: list[list[int]], tok: RealTokenizer, z: torch.Tensor, device: torch.device):
    max_len = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), max_len), tok.pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    inputs = ids[:, :-1].to(device)
    labels = ids[:, 1:].to(device)
    valid = inputs != tok.pad_id
    return inputs, valid, labels, z.to(device)


@torch.no_grad()
def val_decoder_nll(decoder: Decoder, records: list[dict[str, Any]], target_ids: list[list[int]], target_mean: torch.Tensor, tok: RealTokenizer, device: torch.device, amp: bool, batch: int = 64) -> float:
    decoder.eval()
    total = 0.0
    toks = 0
    for s in range(0, len(records), batch):
        seqs = target_ids[s : s + batch]
        z = target_mean[s : s + batch]
        inp, valid, labels, z = make_decoder_batch(seqs, tok, z, device)
        style = torch.zeros((len(seqs),), dtype=torch.long, device=device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits = decoder(inp, valid, z, style)
        n = int((labels != tok.pad_id).sum().item())
        total += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=tok.pad_id, reduction="sum").item())
        toks += n
    return total / max(1, toks)


def train_stage3(records: list[dict[str, Any]], val_records: list[dict[str, Any]], tok: RealTokenizer, args, device: torch.device) -> None:
    run = Path(args.run)
    data_dir = Path(args.data)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    vq_meta = json.loads((run / "stage2_metrics.json").read_text())
    noise_std = float(vq_meta["val"]["noise_std"])
    train_lat = torch.load(data_dir / "latents/train.pt", map_location="cpu", weights_only=False)
    val_lat = torch.load(data_dir / "latents/val.pt", map_location="cpu", weights_only=False)
    target_train = [tok.encode_decoder_target(r["target"], args.max_target_len) for r in records]
    target_val = [tok.encode_decoder_target(r["target"], args.max_target_len) for r in val_records]
    set_seed(args.seed + 6)
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    decoder = Decoder(cfg, num_styles=1).to(device)
    log(f"Stage3 real: params={count_parameters(decoder):,} noise_std={noise_std:.4f} train={len(records)} val={len(val_records)}")
    opt = torch.optim.AdamW(decoder.parameters(), lr=args.s3_lr, weight_decay=0.01)
    steps = math.ceil(len(records) / args.s3_batch)
    total = steps * args.s3_epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total, max(1, int(total * 0.05))))
    rng = random.Random(args.seed + 7)
    best_nll = float("inf")
    best_epoch = 0
    best_state = None
    history = []
    for epoch in range(1, args.s3_epochs + 1):
        decoder.train()
        epoch_order = list(range(len(records)))
        rng.shuffle(epoch_order)
        epoch_order.sort(key=lambda i: len(records[i]["target"]) + rng.random() * 300)
        tot = 0.0
        nb = 0
        for s in range(0, len(epoch_order), args.s3_batch):
            idxs = epoch_order[s : s + args.s3_batch]
            seqs = [target_train[i] for i in idxs]
            z = train_lat["target_mean"][idxs].float()
            z = z + torch.randn_like(z) * (noise_std * args.s3_noise_mult)
            inp, valid, labels, z = make_decoder_batch(seqs, tok, z, device)
            style = torch.zeros((len(idxs),), dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = decoder(inp, valid, z, style)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=tok.pad_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(decoder.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        vnll = val_decoder_nll(decoder, val_records, target_val, val_lat["target_mean"], tok, device, amp)
        row = {"epoch": epoch, "train_ce": tot / nb, "val_nll": vnll, "val_ppl": math.exp(min(vnll, 20.0))}
        history.append(row)
        if vnll < best_nll:
            best_nll = vnll
            best_epoch = epoch
            best_state = copy.deepcopy(decoder.state_dict())
        log(f"  epoch {epoch:02d}/{args.s3_epochs} train_ce={row['train_ce']:.4f} val_nll={vnll:.4f} val_ppl={row['val_ppl']:.2f}")
    decoder.load_state_dict(best_state)
    save_ckpt(run / "decoder.pt", decoder)
    (run / "stage3_metrics.json").write_text(json.dumps({
        "best_epoch": best_epoch, "best_val_nll": best_nll, "history": history, "noise_std": noise_std,
        "config": {"epochs": args.s3_epochs, "batch": args.s3_batch, "lr": args.s3_lr, "noise_mult": args.s3_noise_mult},
    }, indent=2))
    log(f"saved decoder.pt (best val NLL={best_nll:.4f} epoch={best_epoch})")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="Train real-text Text-JEPA stages")
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=["1", "latents", "2", "policy", "3", "all"], required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--max-input-len", type=int, default=448)
    p.add_argument("--max-target-len", type=int, default=192)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--num-codes", type=int, default=32)
    p.add_argument("--infonce-temp", type=float, default=0.1)
    p.add_argument("--s1-epochs", type=int, default=8)
    p.add_argument("--s1-batch-targets", type=int, default=96)
    p.add_argument("--s1-lr", type=float, default=5e-4)
    p.add_argument("--s1-wd", type=float, default=0.01)
    p.add_argument("--latent-batch-size", type=int, default=128)
    p.add_argument("--predictor-dim", type=int, default=256)
    p.add_argument("--s2-epochs", type=int, default=40)
    p.add_argument("--s2-batch", type=int, default=256)
    p.add_argument("--s2-lr", type=float, default=1e-3)
    p.add_argument("--revive-patience", type=int, default=20)
    p.add_argument("--policy-dim", type=int, default=128)
    p.add_argument("--policy-layers", type=int, default=2)
    p.add_argument("--p-epochs", type=int, default=60)
    p.add_argument("--p-batch", type=int, default=256)
    p.add_argument("--p-lr", type=float, default=1e-3)
    p.add_argument("--s3-epochs", type=int, default=4)
    p.add_argument("--s3-batch", type=int, default=32)
    p.add_argument("--s3-lr", type=float, default=3e-4)
    p.add_argument("--s3-noise-mult", type=float, default=1.0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir = Path(args.data)
    tok = RealTokenizer.load(data_dir / "tokenizer.json")
    args.run.mkdir(parents=True, exist_ok=True)
    log(f"device={device} vocab={len(tok)} data={data_dir} run={args.run}")
    train_records = val_records = None
    if args.stage in ("1", "all"):
        train_records = read_jsonl(data_dir / "npc_train_views.jsonl")
        val_records = read_jsonl(data_dir / "npc_val_views.jsonl")
        train_stage1(train_records, val_records, tok, args, device)
    if args.stage in ("latents", "all"):
        precompute_latents(args, tok, device)
    if args.stage in ("2", "all"):
        train_stage2(args, device)
    if args.stage in ("policy", "all"):
        train_policy(args, device)
    if args.stage in ("3", "all"):
        train_records = train_records or read_jsonl(data_dir / "npc_train_views.jsonl")
        val_records = val_records or read_jsonl(data_dir / "npc_val_views.jsonl")
        train_stage3(train_records, val_records, tok, args, device)


if __name__ == "__main__":
    main()
