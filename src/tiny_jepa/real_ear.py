"""Frozen MiniLM 'ears' + trainable zero-BatchNorm InfoNCE projection head."""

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

from .data import cosine_schedule_with_warmup
from .real_data import RealTokenizer, read_jsonl
from .train import multi_positive_infonce

BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class ProjectionHead(nn.Module):
    """384 -> 384 -> 128, LayerNorm inside, affine-free LayerNorm output, L2 norm."""

    def __init__(self, in_dim: int = 384, hidden: int = 384, out_dim: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, out_dim)
        self.out_norm = nn.LayerNorm(out_dim, elementwise_affine=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.norm1(self.fc1(x)))
        return F.normalize(self.out_norm(self.fc2(h)), dim=-1)


def build_keys(records_by: dict[str, list[dict[str, Any]]]):
    keys: list[tuple[str, str]] = []
    key_to_i: dict[tuple[str, str], int] = {}
    def add(system: str, text: str):
        k = (system, text)
        if k not in key_to_i:
            key_to_i[k] = len(keys)
            keys.append(k)
    for rows in records_by.values():
        for r in rows:
            for v in r["views"]:
                add(r["system"], v or r["target"])
            for h in r["history"]:
                add(r["system"], h["text"])
    return keys, key_to_i


def load_minilm(device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BACKBONE)
    model = AutoModel.from_pretrained(BACKBONE).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


def _minilm_batch(tok, systems: list[str], texts: list[str], max_length: int, device: torch.device):
    """Tokenize (system, turn) pairs, preserving the turn when a long system must be truncated."""
    b = len(texts)
    out_ids = torch.full((b, max_length), tok.pad_token_id, dtype=torch.long)
    out_mask = torch.zeros((b, max_length), dtype=torch.long)
    empty = [i for i, s in enumerate(systems) if not s.strip()]
    nonempty = [i for i, s in enumerate(systems) if s.strip()]
    if empty:
        enc = tok([texts[i] for i in empty], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        n = enc["input_ids"].shape[1]
        out_ids[empty, :n] = enc["input_ids"]
        out_mask[empty, :n] = enc["attention_mask"]
    if nonempty:
        raw_systems = [systems[i] for i in nonempty]
        # Reserve at most 128 WordPiece tokens for the system segment.
        sys_ids = tok(raw_systems, add_special_tokens=False, truncation=True, max_length=128)["input_ids"]
        short_systems = [tok.decode(x, skip_special_tokens=True) for x in sys_ids]
        enc = tok(short_systems, [texts[i] for i in nonempty], return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        n = enc["input_ids"].shape[1]
        out_ids[nonempty, :n] = enc["input_ids"]
        out_mask[nonempty, :n] = enc["attention_mask"]
    return out_ids.to(device), out_mask.to(device)


@torch.no_grad()
def extract_backbone(records_by: dict[str, list[dict[str, Any]]], out_path: Path, device: torch.device, batch_size: int = 128, max_length: int = 256):
    keys, _ = build_keys(records_by)
    log(f"MiniLM features: unique inputs={len(keys):,}")
    if out_path.exists():
        obj = torch.load(out_path, map_location="cpu", weights_only=False)
        if obj.get("n") == len(keys):
            log(f"reusing {out_path}")
            return obj["features"]
    tok, model = load_minilm(device)
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    out = torch.empty((len(keys), model.config.hidden_size), dtype=torch.float32)
    order = sorted(range(len(keys)), key=lambda i: len(keys[i][0]) + len(keys[i][1]))
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        systems = [keys[i][0] for i in idxs]
        texts = [keys[i][1] for i in idxs]
        input_ids, attention_mask = _minilm_batch(tok, systems, texts, max_length, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hs = model(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        mask = attention_mask.float()
        pooled = (hs * mask[..., None]).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        out[idxs] = pooled.cpu()
        if (s // batch_size) % 100 == 0:
            log(f"  MiniLM {s + len(idxs)}/{len(keys)}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"features": out, "n": len(keys)}, out_path)
    log(f"saved {out_path} shape={tuple(out.shape)}")
    return out


def _view_features(records: list[dict[str, Any]], features: torch.Tensor, key_to_i) -> torch.Tensor:
    idx = torch.tensor([[key_to_i[(r["system"], v or r["target"])] for v in r["views"]] for r in records], dtype=torch.long)
    return features[idx]  # [N,3,384]


def train_projector(args, device: torch.device) -> None:
    data = Path(args.data)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    rec = {"train": read_jsonl(data / "npc_train_views.jsonl"), "val": read_jsonl(data / "npc_val_views.jsonl"), "ood": read_jsonl(data / "limarp_ood_views.jsonl")}
    keys, key_to_i = build_keys(rec)
    feat_path = data / "minilm_features.pt"
    if args.extract or not feat_path.exists():
        features = extract_backbone(rec, feat_path, device)
    else:
        features = torch.load(feat_path, map_location="cpu", weights_only=False)["features"]
    train_f = _view_features(rec["train"], features, key_to_i)
    val_f = _view_features(rec["val"], features, key_to_i)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    head = ProjectionHead(in_dim=features.shape[1], out_dim=args.state_dim).to(device)
    log(f"Projection head params={sum(p.numel() for p in head.parameters()):,}; backbone frozen; train={len(train_f)} val={len(val_f)}")
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=0.01)
    steps = len(train_f) // args.batch_targets
    total = steps * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total, max(1, int(total * 0.05))))
    rng = random.Random(args.seed + 1)
    best = float("inf")
    best_state = None
    best_epoch = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        head.train()
        order = list(range(len(train_f)))
        rng.shuffle(order)
        tot = 0.0
        nb = 0
        for s in range(0, steps * args.batch_targets, args.batch_targets):
            idx = torch.tensor(order[s : s + args.batch_targets], dtype=torch.long)
            x = train_f[idx].to(device)
            z = head(x.reshape(-1, x.shape[-1])).view(len(idx), 3, -1)
            loss = multi_positive_infonce(z, list(range(len(idx))), args.temperature)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += float(loss.item())
            nb += 1
        head.eval()
        with torch.no_grad():
            vtot = 0.0
            vn = 0
            for s in range(0, len(val_f), args.batch_targets):
                x = val_f[s : s + args.batch_targets].to(device)
                if len(x) < 2:
                    continue
                z = head(x.reshape(-1, x.shape[-1])).view(len(x), 3, -1)
                vtot += float(multi_positive_infonce(z, list(range(len(x))), args.temperature).item()) * len(x)
                vn += len(x)
            val = vtot / max(1, vn)
        row = {"epoch": epoch, "train_infonce": tot / nb, "val_infonce": val, "lr": sched.get_last_lr()[0]}
        history.append(row)
        if val < best:
            best = val
            best_epoch = epoch
            best_state = copy.deepcopy(head.state_dict())
        log(f"  epoch {epoch:02d}/{args.epochs} train={row['train_infonce']:.4f} val={val:.4f}")
    head.load_state_dict(best_state)
    torch.save(head.state_dict(), run / "projector.pt")
    # Save a ModelConfig for Stage 2 (state_dim drives the history predictor/VQ).
    from .real_data import RealTokenizer
    from .real_train import model_config

    bpe_vocab = len(RealTokenizer.load(data / "tokenizer.json"))
    cfg = model_config(bpe_vocab, args.state_dim, 448, 192)
    (run / "model_config.json").write_text(json.dumps(cfg.__dict__, indent=2))
    (run / "stage1_metrics.json").write_text(json.dumps({"backbone": BACKBONE, "backbone_frozen": True, "head_params": sum(p.numel() for p in head.parameters()),
        "best_epoch": best_epoch, "best_val_infonce": best, "history": history}, indent=2))
    log(f"saved projector.pt best val={best:.4f} epoch={best_epoch}")


@torch.no_grad()
def project_features(head: ProjectionHead, feature: torch.Tensor, device: torch.device) -> torch.Tensor:
    head.eval()
    return head(feature.to(device)).float().cpu()


def build_latents(args, device: torch.device) -> None:
    data = Path(args.data)
    run = Path(args.run)
    rec = {"train": read_jsonl(data / "npc_train_views.jsonl"), "val": read_jsonl(data / "npc_val_views.jsonl"), "ood": read_jsonl(data / "limarp_ood_views.jsonl")}
    keys, key_to_i = build_keys(rec)
    features = torch.load(data / "minilm_features.pt", map_location="cpu", weights_only=False)["features"]
    head = ProjectionHead(in_dim=features.shape[1], out_dim=args.state_dim).to(device)
    head.load_state_dict(torch.load(run / "projector.pt", map_location=device, weights_only=True))
    head.eval()
    log(f"projecting {len(keys):,} MiniLM features through head")
    with torch.no_grad():
        zall = torch.empty((len(keys), args.state_dim), dtype=torch.float32)
        for s in range(0, len(keys), 2048):
            zall[s : s + 2048] = project_features(head, features[s : s + 2048], device)
    out_dir = Path(args.latent_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    H = args.history
    for sp, rows in rec.items():
        n = len(rows)
        tv = torch.stack([torch.stack([zall[key_to_i[(r["system"], v or r["target"])]] for v in r["views"]]) for r in rows]).float()
        hist = torch.zeros((n, H, args.state_dim), dtype=torch.float32)
        roles = torch.zeros((n, H), dtype=torch.long)
        valid = torch.zeros((n, H), dtype=torch.bool)
        for i, r in enumerate(rows):
            hs = r["history"][-H:]
            for j, h in enumerate(hs):
                pos = H - len(hs) + j
                hist[i, pos] = zall[key_to_i[(r["system"], h["text"])]]
                roles[i, pos] = 0 if h["role"] == "user" else 1
                valid[i, pos] = True
        torch.save({
            "target_views": tv, "target_mean": tv.mean(1), "target_orig": tv[:, 0],
            "hist_latents": hist, "hist_roles": roles, "hist_valid": valid, "z_prev": hist[:, -1],
        }, out_dir / f"{sp}.pt")
        log(f"  cached {sp}: {n} targets -> {out_dir / (sp + '.pt')}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--latent-dir", type=Path, default=Path("data/real/latents"))
    p.add_argument("--stage", choices=["extract", "head", "latents", "all"], default="all")
    p.add_argument("--device", default="auto")
    p.add_argument("--extract", action="store_true", help="recompute MiniLM features even if cached")
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-targets", type=int, default=96)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--seed", type=int, default=2029)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    if args.stage in ("extract", "head", "all"):
        if args.stage == "extract":
            rec = {"train": read_jsonl(args.data / "npc_train_views.jsonl"), "val": read_jsonl(args.data / "npc_val_views.jsonl"), "ood": read_jsonl(args.data / "limarp_ood_views.jsonl")}
            extract_backbone(rec, args.data / "minilm_features.pt", device)
        else:
            train_projector(args, device)
    if args.stage in ("latents", "all"):
        build_latents(args, device)


if __name__ == "__main__":
    main()
