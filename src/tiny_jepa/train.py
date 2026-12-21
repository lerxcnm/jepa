from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import RunConfig
from .data import (
    STYLE_TO_ID,
    DialogueData,
    cosine_schedule_with_warmup,
    encode_views,
    make_optimizer,
    pad_encoded,
)
from .model import Decoder, Encoder, Predictor, count_parameters, parameter_report
from .sigreg import SIGReg
from .tokenizer import WordTokenizer


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def amp_enabled(args: argparse.Namespace, device: torch.device) -> bool:
    return bool(not args.no_amp and device.type == "cuda" and torch.cuda.is_bf16_supported())


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save_checkpoint(path: str | Path, model: torch.nn.Module) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model


def _write_json(path: str | Path, payload: dict[str, Any]) -> None:
    Path(path).write_text(json.dumps(payload, indent=2))


# ---------------------------------------------------------------------------
# Stage 1: good-view encoder
# ---------------------------------------------------------------------------


def multi_positive_infonce(z: torch.Tensor, node_ids: list[int], temperature: float) -> torch.Tensor:
    """Multi-positive in-batch InfoNCE (VL-JEPA style).

    z: [B, K, D] with K views per node. The K-1 other views of the same node
    are positives; all views of the other B-1 nodes are negatives. Embeddings
    are L2-normalized before the cosine-similarity logits.
    """
    if z.ndim != 3:
        raise ValueError("multi_positive_infonce expects [B, K, D]")
    b, k, d = z.shape
    emb = F.normalize(z.reshape(b * k, d).float(), dim=-1)
    labels = torch.tensor(node_ids, dtype=torch.long, device=z.device).repeat_interleave(k)
    logits = emb @ emb.t() / max(float(temperature), 1e-8)
    self_mask = torch.eye(b * k, dtype=torch.bool, device=z.device)
    pos_mask = (labels[:, None] == labels[None, :]) & ~self_mask
    neg_inf = torch.finfo(logits.dtype).min
    log_denom = torch.logsumexp(logits.masked_fill(self_mask, neg_inf), dim=-1)
    log_num = torch.logsumexp(logits.masked_fill(~pos_mask, neg_inf), dim=-1)
    return (log_denom - log_num).mean()


@torch.no_grad()
def _stage1_validation(
    data: DialogueData,
    encoder: Encoder,
    cfg: RunConfig,
    device: torch.device,
    amp: bool,
    cached_views: list[tuple[int, list[list[int]]]] | None = None,
) -> tuple[float, float, float, list[tuple[int, list[list[int]]]]]:
    """Fixed-view validation objective (same grouping and views every epoch)."""
    c = cfg.stage1
    if cached_views is None:
        cached_views = []
        view_rng = random.Random(4242)
        for node_id in data.by_split["val"]:
            chosen = data.state_card_plus_dialogue_views(node_id, c.views_per_state, view_rng, card_first=True)
            cached_views.append((node_id, chosen))
    encoder.eval()
    sigreg = SIGReg(c.sigreg_slices, c.sigreg_tmax, c.sigreg_knots).to(device)
    sum_pred = sum_reg = sum_loss = 0.0
    total = 0
    # Pack fixed per-node view lists into chunks of batch_nodes nodes so the
    # comparison across epochs and lambdas uses the same samples.
    for chunk_idx, start in enumerate(range(0, len(cached_views), c.batch_nodes)):
        chunk = cached_views[start : start + c.batch_nodes]
        views: list[list[int]] = []
        for _, node_views in chunk:
            views.extend(node_views)
        ids, mask = pad_encoded(views, data.tokenizer.pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            z = encoder(ids, mask).float()
        z = z.view(len(chunk), c.views_per_state, -1)
        if c.objective == "multipositive_infonce":
            node_ids = [nid for nid, _ in chunk]
            vl = multi_positive_infonce(z, node_ids, c.infonce_temperature)
            pred = reg = torch.zeros((), device=device)
        else:
            center = z.mean(dim=1, keepdim=True)
            pred = ((z - center) ** 2).mean()
            gen = torch.Generator(device=device).manual_seed(9000 + chunk_idx)
            reg = sigreg(z.reshape(-1, cfg.model.state_dim), generator=gen)
            vl = (1.0 - c.sigreg_weight) * pred + c.sigreg_weight * reg
        loss = vl
        n = len(views)
        sum_pred += float(pred.item()) * n
        sum_reg += float(reg.item()) * n
        sum_loss += float(loss.item()) * n
        total += n
    return sum_pred / total, sum_reg / total, sum_loss / total, cached_views


def train_stage1(data: DialogueData, cfg: RunConfig, run_dir: Path, device: torch.device, amp: bool) -> None:
    torch.manual_seed(cfg.stage1.seed)
    c = cfg.stage1
    if c.objective not in ("convex_sigreg", "multipositive_infonce"):
        raise ValueError(f"Unknown Stage 1 objective: {c.objective}")
    if c.objective == "convex_sigreg" and not 0.0 <= c.sigreg_weight <= 1.0:
        raise ValueError("Stage 1 uses LeJEPA's convex loss (1-lambda)*pred + lambda*SIGReg; lambda must be in [0, 1]")
    if c.objective == "convex_sigreg":
        log(f"Stage 1: good-view encoder | params={count_parameters(Encoder(cfg.model)):,} | amp={amp} | lambda={c.sigreg_weight}")
        sigreg = SIGReg(c.sigreg_slices, c.sigreg_tmax, c.sigreg_knots).to(device)
    else:
        log(
            f"Stage 1: good-view encoder | params={count_parameters(Encoder(cfg.model)):,} | amp={amp} | "
            f"multi-positive InfoNCE tau={c.infonce_temperature}"
        )
        sigreg = None
    encoder = Encoder(cfg.model).to(device)

    train_ids = list(data.by_split["train"])
    if not train_ids:
        raise RuntimeError("No training nodes")
    steps_per_epoch = math.ceil(len(train_ids) / c.batch_nodes)
    total_steps = steps_per_epoch * c.epochs
    warmup_steps = max(1, int(total_steps * c.warmup_frac))
    opt = make_optimizer(encoder.parameters(), c.lr, c.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, warmup_steps))

    rng = random.Random(c.seed + 100)
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    val_views: list[tuple[int, list[list[int]]]] | None = None
    for epoch in range(1, c.epochs + 1):
        encoder.train()
        order = list(train_ids)
        rng.shuffle(order)
        total_pred = total_reg = total_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), c.batch_nodes):
            batch_nodes = order[start : start + c.batch_nodes]
            views: list[list[int]] = []
            actual_k = None
            for node_id in batch_nodes:
                chosen = data.state_card_plus_dialogue_views(node_id, c.views_per_state, rng, card_first=True)
                actual_k = len(chosen)
                views.extend(chosen)
            ids, mask = pad_encoded(views, data.tokenizer.pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                z = encoder(ids, mask).float()
            z = z.view(len(batch_nodes), actual_k, -1)
            if c.objective == "multipositive_infonce":
                pred_loss = torch.zeros((), device=device)
                reg_loss = torch.zeros((), device=device)
                loss = multi_positive_infonce(z, batch_nodes, c.infonce_temperature)
            else:
                center = z.mean(dim=1, keepdim=True)
                pred_loss = ((z - center) ** 2).mean()
                reg_loss = sigreg(z.reshape(-1, cfg.model.state_dim))
                loss = (1.0 - c.sigreg_weight) * pred_loss + c.sigreg_weight * reg_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if c.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(encoder.parameters(), c.grad_clip)
            opt.step()
            sched.step()
            total_pred += float(pred_loss.item())
            total_reg += float(reg_loss.item())
            total_loss += float(loss.item())
            n_batches += 1
        vp, vr, vl, val_views = _stage1_validation(data, encoder, cfg, device, amp, val_views)
        row = {
            "epoch": epoch,
            "pred": total_pred / n_batches,
            "sigreg": total_reg / n_batches,
            "loss": total_loss / n_batches,
            "val_pred": vp,
            "val_sigreg": vr,
            "val_loss": vl,
            "lr": sched.get_last_lr()[0],
        }
        if vl < best_val:
            best_val = vl
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}
        history.append(row)
        log(
            f"  epoch {epoch:02d}/{c.epochs} pred={row['pred']:.4f} sigreg={row['sigreg']:.4f} "
            f"loss={row['loss']:.4f} val={row['val_loss']:.4f} (p={row['val_pred']:.4f}, r={row['val_sigreg']:.4f}) "
            f"lr={row['lr']:.2e}"
        )

    if best_state is not None:
        encoder.load_state_dict(best_state)
    save_checkpoint(run_dir / "encoder.pt", encoder)
    _write_json(
        run_dir / "stage1_metrics.json",
        {"config": c.__dict__, "history": history, "best_val_loss": best_val, "best_epoch": best_epoch},
    )
    log(f"saved {run_dir / 'encoder.pt'} (best val loss={best_val:.4f} at epoch {best_epoch})")


# ---------------------------------------------------------------------------
# Stage 2 cache + predictor
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_stage2_cache(
    data: DialogueData,
    encoder: Encoder,
    cfg: RunConfig,
    device: torch.device,
    amp: bool,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Encode all fixed state views and all (context view + action) views once."""
    log("Stage 2 cache: encoding state views and candidate-action views with the frozen encoder")
    n, v = len(data.nodes), data.num_views
    state_flat = [seq for node_views in data.view_ids for seq in node_views]
    state_latents = encode_views(encoder, state_flat, data.tokenizer, batch_size, device, amp).view(n, v, cfg.model.state_dim)

    e = len(data.edges)
    action_flat: list[list[int]] = []
    for edge in data.edges:
        edge_id = edge["edge_id"]
        for view_idx in range(v):
            action_flat.append(data.action_input_ids(edge_id, view_idx))
    action_latents = encode_views(encoder, action_flat, data.tokenizer, batch_size, device, amp).view(e, v, cfg.model.state_dim)
    log(f"  state_latents={tuple(state_latents.shape)} action_latents={tuple(action_latents.shape)}")
    return {"state_latents": state_latents, "action_latents": action_latents}


def _group_training_tensors(
    data: DialogueData,
    cache: dict[str, torch.Tensor],
    group: list[int],
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """All five candidate actions for one history, with random views."""
    v = data.num_views
    # The state card is a training-only view. At inference the predictor sees a
    # spoken history, so context-conditioned latents must use dialogue views.
    view_h = rng.randrange(1, v)
    ctx_id = data.edges[group[0]]["context_id"]
    z_h = cache["state_latents"][ctx_id, view_h]
    z_hs, z_as, z_ts = [], [], []
    for edge_id in group:
        edge = data.edges[edge_id]
        z_hs.append(z_h)
        z_as.append(cache["action_latents"][edge_id, view_h])
        z_ts.append(cache["state_latents"][edge["target_id"], rng.randrange(v)])
    return torch.stack(z_hs), torch.stack(z_as), torch.stack(z_ts)


def train_stage2(
    data: DialogueData,
    cfg: RunConfig,
    run_dir: Path,
    device: torch.device,
    amp: bool,
) -> None:
    torch.manual_seed(cfg.stage2.seed)
    c = cfg.stage2
    encoder = Encoder(cfg.model).to(device)
    load_checkpoint(run_dir / "encoder.pt", encoder, device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    cache = build_stage2_cache(data, encoder, cfg, device, amp)
    cache_gpu = {k: v.to(device) for k, v in cache.items()}
    torch.save({k: v.cpu() for k, v in cache.items()}, run_dir / "stage2_cache.pt")

    if c.sigreg_weight < 0.0:
        raise ValueError("SIGReg weight must be non-negative; 0 disables SIGReg")
    log(f"Stage 2: action-conditioned predictor | params={count_parameters(Predictor(cfg.model)):,} | smooth_l1 + {c.sigreg_weight}*SIGReg | scale_by_n={c.sigreg_scale_by_n}")
    predictor = Predictor(cfg.model).to(device)
    sigreg = (
        SIGReg(c.sigreg_slices, c.sigreg_tmax, c.sigreg_knots, scale_by_n=c.sigreg_scale_by_n).to(device)
        if c.sigreg_weight > 0.0
        else None
    )

    groups = list(data.groups["train"])
    if not groups:
        raise RuntimeError("No training groups")
    steps_per_epoch = math.ceil(len(groups) / c.batch_groups)
    total_steps = steps_per_epoch * c.epochs
    opt = make_optimizer(predictor.parameters(), c.lr, c.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * 0.05))))
    rng = random.Random(c.seed + 200)

    history: list[dict[str, Any]] = []
    for epoch in range(1, c.epochs + 1):
        predictor.train()
        order = list(range(len(groups)))
        rng.shuffle(order)
        total_pred = total_reg = total_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), c.batch_groups):
            batch = [groups[i] for i in order[start : start + c.batch_groups]]
            z_hs, z_as, z_ts = [], [], []
            for group in batch:
                zh, za, zt = _group_training_tensors(data, cache_gpu, group, rng)
                z_hs.append(zh)
                z_as.append(za)
                z_ts.append(zt)
            z_h = torch.cat(z_hs, dim=0)
            z_a = torch.cat(z_as, dim=0)
            z_t = torch.cat(z_ts, dim=0)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pred = predictor(z_h, z_a).float()
            pred_loss = F.smooth_l1_loss(pred, z_t, beta=c.smooth_l1_beta)
            if sigreg is not None:
                reg_loss = sigreg(pred)
                loss = pred_loss + c.sigreg_weight * reg_loss
            else:
                reg_loss = torch.zeros((), device=device)
                loss = pred_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if c.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(predictor.parameters(), c.grad_clip)
            opt.step()
            sched.step()
            total_pred += float(pred_loss.item())
            total_reg += float(reg_loss.item())
            total_loss += float(loss.item())
            n_batches += 1
        row = {
            "epoch": epoch,
            "smooth_l1": total_pred / n_batches,
            "sigreg": total_reg / n_batches,
            "loss": total_loss / n_batches,
            "lr": sched.get_last_lr()[0],
        }
        history.append(row)
        log(f"  epoch {epoch:02d}/{c.epochs} smooth_l1={row['smooth_l1']:.4f} sigreg={row['sigreg']:.4f} loss={row['loss']:.4f}")

    # Noise calibration on validation means: the decoder must tolerate roughly
    # the latent error an actual one-step prediction makes.
    predictor.eval()
    residuals: list[torch.Tensor] = []
    with torch.no_grad():
        for group in data.groups["val"]:
            # Deployment context: one dialogue view (index 1), never the card.
            z_h = torch.stack([cache_gpu["state_latents"][data.edges[e]["context_id"], 1] for e in group]).to(device)
            z_a = torch.stack([cache_gpu["action_latents"][e, 1] for e in group]).to(device)
            z_t = torch.stack([cache_gpu["state_latents"][data.edges[e]["target_id"]].mean(dim=0) for e in group]).to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                pred = predictor(z_h, z_a).float()
            residuals.append((pred - z_t).reshape(-1).cpu())
    residual = torch.cat(residuals)
    noise_std = float(torch.sqrt((residual**2).mean()).item())
    cache["noise_std"] = torch.tensor(noise_std)
    torch.save(cache, run_dir / "stage2_cache.pt")

    save_checkpoint(run_dir / "predictor.pt", predictor)
    _write_json(
        run_dir / "stage2_metrics.json",
        {"config": c.__dict__, "history": history, "val_noise_std": noise_std},
    )
    log(f"  validation residual std (per coordinate) = {noise_std:.4f}; saved predictor.pt and stage2_cache.pt")


# ---------------------------------------------------------------------------
# Stage 3: decoupled decoder
# ---------------------------------------------------------------------------


def _decoder_batch(
    data: DialogueData,
    state_latents: torch.Tensor,
    items: list[tuple[int, int]],
    noise_std: float,
    noise_mult: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return shifted input ids, labels, style ids, and noisy latents."""
    seqs = []
    zs = []
    styles = []
    for node_id, view_idx in items:
        node = data.nodes[node_id]
        seqs.append(data.turn_ids[node_id][view_idx])
        zs.append(state_latents[node_id].mean(dim=0))
        styles.append(STYLE_TO_ID[node["actor"]])
    z = torch.stack(zs).to(device)
    if noise_std > 0 and noise_mult > 0:
        z = z + torch.randn_like(z) * (noise_std * noise_mult)
    style = torch.tensor(styles, dtype=torch.long, device=device)
    max_len = max(len(s) for s in seqs)
    pad_id = data.tokenizer.pad_id
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids[:, :-1].to(device), ids[:, 1:].to(device), style, z


def train_stage3(
    data: DialogueData,
    cfg: RunConfig,
    run_dir: Path,
    device: torch.device,
    amp: bool,
) -> None:
    torch.manual_seed(cfg.stage3.seed)
    c = cfg.stage3
    cache_path = run_dir / "stage2_cache.pt"
    if not cache_path.exists():
        raise RuntimeError("Stage 3 needs stage2_cache.pt; run Stage 2 first")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    state_latents = cache["state_latents"]
    noise_std = float(cache["noise_std"].item())
    log(f"Stage 3: decoupled decoder | params={count_parameters(Decoder(cfg.model, data.num_styles)):,} | latent noise std={noise_std:.4f}")

    decoder = Decoder(cfg.model, data.num_styles).to(device)
    items = [(node_id, j) for node_id in data.by_split["train"] for j in range(data.num_dialogue_views)]
    if not items:
        raise RuntimeError("No decoder training targets")
    steps_per_epoch = math.ceil(len(items) / c.batch_size)
    total_steps = steps_per_epoch * c.epochs
    opt = make_optimizer(decoder.parameters(), c.lr, c.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * c.warmup_frac))))
    rng = random.Random(c.seed + 300)
    pad_id = data.tokenizer.pad_id

    history: list[dict[str, Any]] = []
    for epoch in range(1, c.epochs + 1):
        decoder.train()
        order = list(items)
        rng.shuffle(order)
        total_loss = 0.0
        total_tokens = 0
        total_correct = 0
        n_batches = 0
        for start in range(0, len(order), c.batch_size):
            batch = order[start : start + c.batch_size]
            inp, labels, style, z = _decoder_batch(data, state_latents, batch, noise_std, c.noise_mult, device)
            valid = inp != pad_id
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = decoder(inp, valid, z, style)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=pad_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if c.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), c.grad_clip)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n_batches += 1
        row = {"epoch": epoch, "loss": total_loss / n_batches, "lr": sched.get_last_lr()[0]}
        history.append(row)
        log(f"  epoch {epoch:02d}/{c.epochs} ce={row['loss']:.4f} lr={row['lr']:.2e}")

    save_checkpoint(run_dir / "decoder.pt", decoder)
    _write_json(run_dir / "stage3_metrics.json", {"config": c.__dict__, "history": history})


def _decoder_batch_from_map(
    data: DialogueData,
    z_map: dict[int, torch.Tensor],
    items: list[tuple[int, int]],
    noise_std: float,
    noise_mult: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = []
    zs = []
    styles = []
    for node_id, view_idx in items:
        node = data.nodes[node_id]
        seqs.append(data.turn_ids[node_id][view_idx])
        zs.append(z_map[node_id])
        styles.append(STYLE_TO_ID[node["actor"]])
    z = torch.stack(zs).to(device)
    if noise_std > 0 and noise_mult > 0:
        z = z + torch.randn_like(z) * (noise_std * noise_mult)
    style = torch.tensor(styles, dtype=torch.long, device=device)
    max_len = max(len(s) for s in seqs)
    pad_id = data.tokenizer.pad_id
    ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return ids[:, :-1].to(device), ids[:, 1:].to(device), style, z


def train_stage3b(
    data: DialogueData,
    cfg: RunConfig,
    run_dir: Path,
    device: torch.device,
    amp: bool,
) -> None:
    """Fine-tune the frozen-brain decoder on cached predicted latents.

    This is only a readout calibration: encoder and predictor stay frozen and
    no gradient flows into them. A separate checkpoint is saved so the
    noisy-oracle decoder and its controls stay intact.
    """
    torch.manual_seed(cfg.stage3b.seed)
    c = cfg.stage3b
    cache_path = run_dir / "stage2_cache.pt"
    if not cache_path.exists() or not (run_dir / "predictor.pt").exists():
        raise RuntimeError("Stage 3b needs predictor.pt and stage2_cache.pt; run Stages 2 and 3 first")
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    predictor = Predictor(cfg.model).to(device)
    load_checkpoint(run_dir / "predictor.pt", predictor, device)
    predictor.eval()
    for p in predictor.parameters():
        p.requires_grad_(False)

    state_latents = cache["state_latents"].to(device)
    action_latents = cache["action_latents"].to(device)
    z_map: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for edge in data.edges:
            if edge["split"] != "train":
                continue
            z_h = state_latents[edge["context_id"], 1].unsqueeze(0)
            z_a = action_latents[edge["edge_id"], 1].unsqueeze(0)
            z_map[edge["target_id"]] = predictor(z_h, z_a).float()[0].cpu()

    decoder = Decoder(cfg.model, data.num_styles).to(device)
    load_checkpoint(run_dir / "decoder.pt", decoder, device)
    items = [(node_id, j) for node_id in z_map for j in range(data.num_dialogue_views)]
    if not items:
        raise RuntimeError("No cached predicted-latent targets for Stage 3b")
    noise_std = float(cache["noise_std"].item())
    log(
        f"Stage 3b: readout fine-tune on cached predicted latents | params={count_parameters(decoder):,} | "
        f"targets={len(items)} | noise_mult={c.noise_mult}"
    )

    steps_per_epoch = math.ceil(len(items) / c.batch_size)
    total_steps = steps_per_epoch * c.epochs
    opt = make_optimizer(decoder.parameters(), c.lr, c.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * c.warmup_frac))))
    rng = random.Random(c.seed + 400)
    pad_id = data.tokenizer.pad_id
    history: list[dict[str, Any]] = []
    for epoch in range(1, c.epochs + 1):
        decoder.train()
        order = list(items)
        rng.shuffle(order)
        total_loss = 0.0
        n_batches = 0
        for start in range(0, len(order), c.batch_size):
            batch = order[start : start + c.batch_size]
            inp, labels, style, z = _decoder_batch_from_map(data, z_map, batch, noise_std, c.noise_mult, device)
            valid = inp != pad_id
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = decoder(inp, valid, z, style)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=pad_id)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if c.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(decoder.parameters(), c.grad_clip)
            opt.step()
            sched.step()
            total_loss += float(loss.item())
            n_batches += 1
        row = {"epoch": epoch, "loss": total_loss / n_batches, "lr": sched.get_last_lr()[0]}
        history.append(row)
        log(f"  epoch {epoch:02d}/{c.epochs} ce={row['loss']:.4f} lr={row['lr']:.2e}")

    save_checkpoint(run_dir / "decoder_predft.pt", decoder)
    _write_json(run_dir / "stage3b_metrics.json", {"config": c.__dict__, "history": history})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train tiny Text-JEPA stages")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--stage", choices=["1", "2", "3", "3b", "all"], default="all")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    cfg = RunConfig.load(args.config)
    device = resolve_device(args.device)
    amp = amp_enabled(args, device)
    set_seed(0)
    args.run.mkdir(parents=True, exist_ok=True)
    data = DialogueData(args.data, cfg.model)
    tokenizer = data.tokenizer
    # Keep the resolved tokenizer vocabulary and configuration with the run.
    tokenizer.save(args.run / "tokenizer.json")
    _write_json(args.run / "config.json", cfg.to_dict())
    log(f"device={device} data={args.data} run={args.run} vocab={len(tokenizer)}")
    log(f"parameters={parameter_report(cfg.model, data.num_styles)}")

    if args.stage in ("1", "all"):
        train_stage1(data, cfg, args.run, device, amp)
    if args.stage in ("2", "all"):
        train_stage2(data, cfg, args.run, device, amp)
    if args.stage in ("3", "all"):
        train_stage3(data, cfg, args.run, device, amp)
    if args.stage == "3b":
        train_stage3b(data, cfg, args.run, device, amp)
    if args.stage == "all":
        from .evaluate import main as evaluate_main

        log("running evaluation gates")
        import sys

        old = sys.argv
        try:
            sys.argv = ["tiny_jepa.evaluate", "--data", str(args.data), "--run", str(args.run), "--device", str(device)]
            evaluate_main()
        finally:
            sys.argv = old


if __name__ == "__main__":
    main()
