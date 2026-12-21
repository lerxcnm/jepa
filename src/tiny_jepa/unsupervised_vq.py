"""Unsupervised discrete-action smoke test on frozen Option B latents.

The inverse dynamics model sees (z_t, z_{t+1}) and passes through a straight-
through VQ codebook. The forward predictor sees only (z_t, code) and predicts
z_{t+1}. Ground-truth ``move`` labels and ``action_text`` are never read during
training; they are used only in the post-hoc NMI / purity evaluation.

Frozen resources: state latents from ``<base-run>/stage2_cache.pt`` (computed
by the frozen Option B encoder) and ``<base-run>/decoder.pt``. This module
does not instantiate an encoder or train the decoder.
"""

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
from torch import nn

from .config import RunConfig
from .data import STYLE_TO_ID, DialogueData
from .evaluate import _decode_batches
from .model import Predictor, count_parameters
from .semantics import aggregate_scores, score_generation
from .tokenizer import WordTokenizer
from .world import MOVES


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class VQIDM(nn.Module):
    """Tiny inverse model from a transition pair to a unit-norm bottleneck."""

    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, state_dim),
        )

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(torch.cat([z_t, z_next], dim=-1)), dim=-1)


class VQTransitionModel(nn.Module):
    def __init__(self, cfg: RunConfig, num_codes: int = 8, idm_hidden: int = 256):
        super().__init__()
        self.cfg = cfg
        self.num_codes = num_codes
        self.state_dim = cfg.model.state_dim
        self.idm = VQIDM(self.state_dim, hidden=idm_hidden)
        self.codebook = nn.Parameter(torch.randn(num_codes, self.state_dim))
        # Same forward predictor architecture as the supervised prototype.
        self.predictor = Predictor(cfg.model)

    def quantize(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e = self.codebook
        dist = torch.cdist(h, e, p=2).square()
        k = dist.argmin(dim=-1)
        chosen = e[k]
        quantized = h + (chosen - h).detach()  # forward value is E[k]; STE to IDM
        return quantized, k, chosen, dist

    def infer_codes(self, z_t: torch.Tensor, z_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.idm(z_t, z_next)
        dist = torch.cdist(h, self.codebook, p=2).square()
        return dist.argmin(dim=-1), h

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.idm(z_t, z_next)
        quantized, k, chosen, _ = self.quantize(h)
        pred = self.predictor(z_t, quantized)
        return pred, k, h, chosen


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pairs(data: DialogueData, state_latents: torch.Tensor, split: str) -> dict[str, torch.Tensor]:
    """Build training/eval pairs from frozen state latents only.

    No `move`, `action_text`, or action-latent tensor is touched here.
    """
    state_latents = state_latents.float()
    edges = [e for e in data.edges if e["split"] == split]
    ctx_ids = torch.tensor([e["context_id"] for e in edges], dtype=torch.long)
    tgt_ids = torch.tensor([e["target_id"] for e in edges], dtype=torch.long)
    return {
        "edge_ids": torch.tensor([e["edge_id"] for e in edges], dtype=torch.long),
        "z_t": state_latents[ctx_ids, 1],             # spoken-history view, as in Stage 2
        "z_next": state_latents[tgt_ids].mean(dim=1),  # canonical target mean, as in Stage 2
        "target_ids": tgt_ids,
    }


def code_health(codes: torch.Tensor, num_codes: int) -> dict[str, Any]:
    counts = torch.bincount(codes, minlength=num_codes).float()
    total = counts.sum().clamp_min(1.0)
    p = counts / total
    entropy = -(p[p > 0] * p[p > 0].log()).sum()
    return {
        "counts": counts.long().tolist(),
        "active_codes": int((counts > 0).sum().item()),
        "perplexity": float(entropy.exp().item()),
        "normalized_entropy": float((entropy / math.log(num_codes)).item()),
    }


def nmi_and_purity(codes: torch.Tensor, labels: torch.Tensor, num_codes: int, num_classes: int) -> dict[str, Any]:
    """NMI = I(K;Y) / sqrt(H(K) H(Y)); purity = sum_k max_y count(k,y) / N."""
    c = codes.detach().cpu().long()
    y = labels.detach().cpu().long()
    n = len(c)
    joint = torch.zeros(num_codes, num_classes, dtype=torch.float64)
    for code, label in zip(c.tolist(), y.tolist()):
        joint[code, label] += 1.0
    p_k = joint.sum(dim=1) / n
    p_y = joint.sum(dim=0) / n
    p_ky = joint / n
    h_k = -(p_k[p_k > 0] * p_k[p_k > 0].log()).sum()
    h_y = -(p_y[p_y > 0] * p_y[p_y > 0].log()).sum()
    nz = p_ky > 0
    mi = (p_ky[nz] * (p_ky[nz].log() - p_k[:, None].expand_as(p_ky)[nz].log() - p_y[None, :].expand_as(p_ky)[nz].log())).sum()
    denominator = torch.sqrt(h_k * h_y)
    nmi = float((mi / denominator).item()) if float(denominator) > 0 else 0.0
    purity = float((joint.max(dim=1).values.sum() / n).item()) if n else 0.0
    return {
        "nmi": nmi,
        "purity": purity,
        "code_entropy": float(h_k.item()),
        "label_entropy": float(h_y.item()),
        "mutual_information": float(mi.item()),
        "contingency": joint.long().tolist(),
    }


@torch.no_grad()
def evaluate_val(model: VQTransitionModel, val: dict[str, torch.Tensor], device: torch.device) -> tuple[float, dict[str, Any]]:
    model.eval()
    z_t = val["z_t"].to(device)
    z_next = val["z_next"].to(device)
    h = model.idm(z_t, z_next)
    k = torch.cdist(h, model.codebook, p=2).square().argmin(dim=-1)
    code_vec = model.codebook[k]
    pred = model.predictor(z_t, code_vec)
    loss = float(F.smooth_l1_loss(pred, z_next, beta=1.0).item())
    health = code_health(k.cpu(), model.num_codes)
    return loss, health


def train_vq_model(
    data: DialogueData,
    base_cache: dict[str, torch.Tensor],
    base_cfg: RunConfig,
    run_dir: Path,
    device: torch.device,
    *, 
    epochs: int = 80,
    batch_size: int = 128,
    lr: float = 1e-3,
    num_codes: int = 8,
    idm_hidden: int = 256,
    commitment_weight: float = 0.25,
    codebook_weight: float = 0.25,
    revive_patience: int = 20,
    seed: int = 7,
) -> tuple[VQTransitionModel, dict[str, Any]]:
    set_seed(seed)
    state_latents = base_cache["state_latents"].float()
    train = load_pairs(data, state_latents, "train")
    val = load_pairs(data, state_latents, "val")
    train_t, train_next = train["z_t"], train["z_next"]
    train_n = len(train_t)
    log(
        f"VQ smoke training: pairs={train_n} codes={num_codes} epochs={epochs} batch={batch_size} "
        f"idm_params={count_parameters(VQIDM(base_cfg.model.state_dim, idm_hidden)):,} "
        f"predictor_params={count_parameters(Predictor(base_cfg.model)):,} "
        f"frozen base={base_cache['state_latents'].shape[-1]}D state latents"
    )

    model = VQTransitionModel(base_cfg, num_codes=num_codes, idm_hidden=idm_hidden).to(device)
    # Initialize codebook from K current IDM outputs in the first batch; never
    # from target labels. These are only initial centroids.
    init_perm = torch.randperm(train_n)[:batch_size]
    with torch.no_grad():
        h_init = model.idm(train_t[init_perm].to(device), train_next[init_perm].to(device))
        model.codebook.copy_(h_init[:num_codes].detach())

    opt = torch.optim.AdamW(
        [
            {"params": model.idm.parameters(), "lr": lr, "weight_decay": 0.01},
            {"params": model.predictor.parameters(), "lr": lr, "weight_decay": 0.01},
            {"params": [model.codebook], "lr": lr, "weight_decay": 0.0},
        ]
    )
    steps_per_epoch = math.ceil(train_n / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda step: (
            float(step + 1) / warmup_steps if step < warmup_steps
            else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        ),
    )

    rng = random.Random(seed)
    dead_steps = torch.zeros(num_codes, dtype=torch.long)
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(train_n))
        rng.shuffle(order)
        sums = {"pred": 0.0, "commit": 0.0, "codebook": 0.0, "loss": 0.0}
        n_batches = 0
        for start in range(0, train_n, batch_size):
            idx = torch.tensor(order[start : start + batch_size], dtype=torch.long)
            z_t = train_t[idx].to(device)
            z_next = train_next[idx].to(device)
            pred, k, h, chosen = model(z_t, z_next)
            pred_loss = F.smooth_l1_loss(pred, z_next, beta=1.0)
            commit_loss = F.mse_loss(h, chosen.detach())
            codebook_loss = F.mse_loss(chosen, h.detach())
            loss = pred_loss + commitment_weight * commit_loss + codebook_weight * codebook_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(model.idm.parameters()) + list(model.predictor.parameters()) + [model.codebook],
                1.0,
            )
            opt.step()
            sched.step()

            # Dead-code revival: a code unused for revive_patience batches is
            # reset to a random current IDM output (steepest-descent VQ style).
            with torch.no_grad():
                used = torch.bincount(k.detach(), minlength=num_codes)
                dead_steps = torch.where(used.cpu() > 0, torch.zeros_like(dead_steps), dead_steps + 1)
                for code_id in (dead_steps > revive_patience).nonzero(as_tuple=False).flatten().tolist():
                    donor = int(torch.randint(0, h.shape[0], (1,)).item())
                    model.codebook[code_id].copy_(h[donor].detach())
                    dead_steps[code_id] = 0
            sums["pred"] += float(pred_loss.item())
            sums["commit"] += float(commit_loss.item())
            sums["codebook"] += float(codebook_loss.item())
            sums["loss"] += float(loss.item())
            n_batches += 1

        val_loss, val_health = evaluate_val(model, val, device)
        row = {
            "epoch": epoch,
            "train_pred": sums["pred"] / n_batches,
            "commit": sums["commit"] / n_batches,
            "codebook": sums["codebook"] / n_batches,
            "train_loss": sums["loss"] / n_batches,
            "val_smooth_l1": val_loss,
            "val_active_codes": val_health["active_codes"],
            "val_code_perplexity": val_health["perplexity"],
            "lr": sched.get_last_lr()[0],
        }
        history.append(row)
        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = {
                "model": copy.deepcopy(model.state_dict()),
                "epoch": epoch,
                "val_loss": val_loss,
            }
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            log(
                f"  epoch {epoch:03d}/{epochs} train pred={row['train_pred']:.4f} commit={row['commit']:.4f} "
                f"cb={row['codebook']:.4f} val={val_loss:.4f} active={val_health['active_codes']} "
                f"ppl={val_health['perplexity']:.2f}"
            )

    assert best_state is not None
    model.load_state_dict(best_state["model"])
    model.eval()
    meta = {
        "best_epoch": best_epoch,
        "best_val_smooth_l1": best_val,
        "history": history,
        "config": {
            "epochs": epochs, "batch_size": batch_size, "lr": lr, "num_codes": num_codes,
            "idm_hidden": idm_hidden, "commitment_weight": commitment_weight,
            "codebook_weight": codebook_weight, "revive_patience": revive_patience, "seed": seed,
        },
        "params": {
            "idm": count_parameters(model.idm),
            "predictor": count_parameters(model.predictor),
            "codebook": model.codebook.numel(),
            "total_trainable": count_parameters(model.idm) + count_parameters(model.predictor) + model.codebook.numel(),
        },
    }
    torch.save({"model": model.state_dict(), "meta": meta}, run_dir / "vq_idm.pt")
    (run_dir / "vq_idm_metrics.json").write_text(json.dumps(meta, indent=2))
    log(f"saved {run_dir / 'vq_idm.pt'} (best val {best_val:.4f} at epoch {best_epoch})")
    return model, meta


@torch.no_grad()
def evaluate_unsupervised(
    data: DialogueData,
    base_cache: dict[str, torch.Tensor],
    base_cfg: RunConfig,
    model: VQTransitionModel,
    base_run: Path,
    run_dir: Path,
    device: torch.device,
    *,
    decoder_file: str = "decoder.pt",
    h256: bool | None = None,
) -> dict[str, Any]:
    """Test-split gates. Ground-truth moves are read here and nowhere earlier."""
    model.eval()
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    state_latents = base_cache["state_latents"].float()
    test = load_pairs(data, state_latents, "test")
    z_t = test["z_t"].to(device)
    z_next = test["z_next"].to(device)
    edge_ids = test["edge_ids"].tolist()
    target_ids = test["target_ids"].tolist()
    edges = [data.edges[e] for e in edge_ids]
    num_classes = len(MOVES)
    move_to_idx = {m: i for i, m in enumerate(MOVES)}
    true_moves = torch.tensor([move_to_idx[e["move"]] for e in edges], dtype=torch.long)

    k, _ = model.infer_codes(z_t, z_next)
    codes = k.detach().cpu()
    code_vec = model.codebook[k]
    pred = model.predictor(z_t, code_vec)
    normal_l1 = float(F.smooth_l1_loss(pred, z_next, beta=1.0).item())
    normal_mse = float(F.mse_loss(pred, z_next).item())
    normal_cos = float(F.cosine_similarity(pred, z_next, dim=-1).mean().item())

    gen = torch.Generator().manual_seed(2029)
    perm = torch.randperm(len(z_t), generator=gen).to(device)
    pred_shuf = model.predictor(z_t[perm], code_vec)
    shuffled_l1 = float(F.smooth_l1_loss(pred_shuf, z_next, beta=1.0).item())
    shuffled_mse = float(F.mse_loss(pred_shuf, z_next).item())
    shuffled_cos = float(F.cosine_similarity(pred_shuf, z_next, dim=-1).mean().item())

    health = code_health(codes, model.num_codes)
    discovery = nmi_and_purity(codes, true_moves, model.num_codes, num_classes)
    train_pairs = load_pairs(data, state_latents, "train")
    k_train, _ = model.infer_codes(train_pairs["z_t"].to(device), train_pairs["z_next"].to(device))
    # Constant-target baseline for judging the anti-leak error spike.
    mean_target_l1 = float(F.smooth_l1_loss(z_next.mean(dim=0, keepdim=True).expand_as(z_next), z_next, beta=1.0).item())

    # Frozen Stage 3 decoder: loads the option-B decoder but never optimizes it.
    tokenizer = WordTokenizer.load(base_run / "tokenizer.json")
    cfg = RunConfig.load(base_run / "config.json")
    # Only the decoder is needed; load state dict directly to avoid touching any world module.
    from .model import Decoder

    decoder = Decoder(cfg.model, data.num_styles).to(device)
    decoder.load_state_dict(torch.load(base_run / decoder_file, map_location=device, weights_only=True))
    decoder.eval()
    style_ids = torch.tensor([STYLE_TO_ID[data.nodes[t]["actor"]] for t in target_ids], dtype=torch.long)
    max_new = cfg.model.max_target_len - 1
    texts = _decode_batches(decoder, pred.float().cpu(), style_ids, tokenizer, max_new, device, amp)
    rows = [score_generation(text, data.nodes[tid]) for text, tid in zip(texts, target_ids)]
    readout = aggregate_scores(rows)

    baseline_path = base_run / "stage3_eval.json"
    supervised_baseline = None
    if baseline_path.exists():
        baseline = json.loads(baseline_path.read_text())
        supervised_baseline = baseline.get("results", {}).get("predicted", {}).get("joint")

    gates = {
        "codebook_active_codes_at_least_4": bool(health["active_codes"] >= 4),
        "codebook_perplexity_at_least_3": bool(health["perplexity"] >= 3.0),
        "move_nmi_at_least_0.5": bool(discovery["nmi"] >= 0.5),
        "move_purity_at_least_0.7": bool(discovery["purity"] >= 0.7),
        "shuffled_zt_error_at_least_2x": bool(shuffled_l1 >= 2.0 * normal_l1 and shuffled_mse >= 2.0 * normal_mse),
        "readout_joint_at_least_0.5": bool(readout["joint"] >= 0.5),
    }
    report = {
        "split": "test",
        "n_examples": len(edges),
        "num_codes": model.num_codes,
        "codebook_health_test": health,
        "codebook_health_train": code_health(k_train.cpu(), model.num_codes),
        "move_discovery_test": {k2: v for k2, v in discovery.items() if k2 != "contingency"},
        "code_by_move_contingency": {"moves": MOVES, "matrix": discovery["contingency"]},
        "anti_leakage": {
            "normal_smooth_l1": normal_l1,
            "shuffled_zt_smooth_l1": shuffled_l1,
            "smooth_l1_ratio_shuffled_over_normal": shuffled_l1 / max(normal_l1, 1e-12),
            "normal_mse": normal_mse,
            "shuffled_zt_mse": shuffled_mse,
            "mse_ratio_shuffled_over_normal": shuffled_mse / max(normal_mse, 1e-12),
            "normal_cosine": normal_cos,
            "shuffled_zt_cosine": shuffled_cos,
            "mean_target_smooth_l1_baseline": mean_target_l1,
        },
        "readout_predicted_joint": readout["joint"],
        "readout_predicted": readout,
        "supervised_optionB_predicted_joint": supervised_baseline,
        "readout_vs_supervised_ratio": (readout["joint"] / supervised_baseline) if supervised_baseline else None,
        "gates": gates,
        "all_pass": bool(all(gates.values())),
        "generation_previews": texts[:8],
        "note": "Codes at test are inferred by the IDM from the observed (z_t, z_{t+1}); the forward predictor and decoder only receive (z_t, code). Move labels are used only in these post-hoc metrics.",
    }
    (run_dir / "vq_idm_eval.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Unsupervised VQ-IDM smoke test on frozen Option B latents")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--codes", type=int, default=8)
    parser.add_argument("--idm-hidden", type=int, default=256)
    parser.add_argument("--commitment-weight", type=float, default=0.25)
    parser.add_argument("--codebook-weight", type=float, default=0.25)
    parser.add_argument("--revive-patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--decoder-file", default="decoder.pt")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    args.run.mkdir(parents=True, exist_ok=True)
    base_cfg = RunConfig.load(args.base_run / "config.json")
    tokenizer = WordTokenizer.load(args.base_run / "tokenizer.json")
    data = DialogueData(args.data, base_cfg.model, tokenizer)
    base_cache = torch.load(args.base_run / "stage2_cache.pt", map_location="cpu", weights_only=False)
    log(f"device={device} data={args.data} base_run={args.base_run} run={args.run}")

    if args.eval_only:
        ckpt = torch.load(args.run / "vq_idm.pt", map_location=device, weights_only=False)
        model = VQTransitionModel(base_cfg, num_codes=int(ckpt["meta"]["config"]["num_codes"]), idm_hidden=int(ckpt["meta"]["config"]["idm_hidden"])).to(device)
        model.load_state_dict(ckpt["model"])
        meta = ckpt["meta"]
    else:
        model, meta = train_vq_model(
            data, base_cache, base_cfg, args.run, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, num_codes=args.codes,
            idm_hidden=args.idm_hidden, commitment_weight=args.commitment_weight,
            codebook_weight=args.codebook_weight, revive_patience=args.revive_patience, seed=args.seed,
        )
    report = evaluate_unsupervised(
        data, base_cache, base_cfg, model, args.base_run, args.run, device, decoder_file=args.decoder_file,
    )

    print(f"\nbest_epoch={meta['best_epoch']} best_val_smooth_l1={meta['best_val_smooth_l1']:.4f}")
    print("codebook health (test):", report["codebook_health_test"])
    print("move discovery (test):", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report["move_discovery_test"].items()})
    print("anti-leakage:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in report["anti_leakage"].items()})
    print(f"readout joint={report['readout_predicted_joint']:.4f} supervised_baseline={report['supervised_optionB_predicted_joint']} ratio={report['readout_vs_supervised_ratio']}")
    print("contingency code x [ask,reassure,tease,refuse,reveal]:", report["code_by_move_contingency"]["matrix"])
    for key, value in report["gates"].items():
        print(f"  {'PASS' if value else 'FAIL'}  {key}")
    print("all_pass=", report["all_pass"])
    print("example:", report["generation_previews"][0] if report["generation_previews"] else "")


if __name__ == "__main__":
    main()
