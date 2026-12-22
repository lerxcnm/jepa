"""Encode sentence beats with the frozen Stage 1 autoencoder into Stage 2 caches."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .lcm_ae import load_ae, load_t5_tokenizer
from .real_data import read_jsonl


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--ae", type=Path, default=Path("runs/lcm_sentence_ae/ae_best.pt"))
    p.add_argument("--out-dir", type=Path, default=Path("data/lcm_sentence/latents"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--history", type=int, default=8)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    tok = load_t5_tokenizer()
    ae, ck = load_ae(args.ae, device)
    D = ae.latent_dim
    splits = {"train": "records_train.jsonl", "val": "records_val.jsonl", "ood": "records_ood.jsonl"}
    rows_by = {sp: read_jsonl(Path(args.data_dir) / fn) for sp, fn in splits.items()}
    keys: list[str] = []
    seen: set[str] = set()
    for rows in rows_by.values():
        for r in rows:
            for t in [r["target"]] + [h["text"] for h in r["history"]]:
                if t not in seen:
                    seen.add(t)
                    keys.append(t)
    log(f"unique beat texts to encode: {len(keys):,}")
    # Sort by length to reduce padding overhead during encoder batches.
    order = sorted(range(len(keys)), key=lambda i: len(keys[i]))
    sorted_texts = [keys[i] for i in order]
    t0 = time.time()
    z_sorted = ae.encode_texts(tok, sorted_texts, device, batch_size=args.batch_size)
    z_all = torch.empty((len(keys), D), dtype=torch.float32)
    z_all[torch.tensor(order, dtype=torch.long)] = z_sorted.float()
    key_to_i = {k: i for i, k in enumerate(keys)}
    log(f"encoded {len(keys):,} texts in {time.time()-t0:.0f}s; raw latent norm mean={z_all.norm(dim=-1).mean():.3f} "
        f"meanvec={z_all.mean(0).norm():.3f} std={z_all.std(0).mean():.3f}")
    # Standardize AE latents for Stage 2 using train-target statistics only.
    train_tgt_idx = torch.tensor([key_to_i[r["target"]] for r in rows_by["train"]], dtype=torch.long)
    z_train_targets = z_all[train_tgt_idx]
    latent_mean = z_train_targets.mean(dim=0)
    latent_scale = z_train_targets.std(dim=0).clamp_min(1e-4)
    z_all = (z_all - latent_mean) / latent_scale
    log(f"standardized latents for Stage 2: meanvec={z_all.mean(0).norm():.3f} "
        f"norm mean={z_all.norm(dim=-1).mean():.3f}; train target latent norm={z_all[train_tgt_idx].norm(dim=-1).mean():.3f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    H = args.history
    for sp, rows in rows_by.items():
        n = len(rows)
        target = torch.stack([z_all[key_to_i[r["target"]]] for r in rows]).float()
        hist = torch.zeros((n, H, D), dtype=torch.float32)
        roles = torch.zeros((n, H), dtype=torch.long)
        valid = torch.zeros((n, H), dtype=torch.bool)
        for i, r in enumerate(rows):
            hs = r["history"][-H:]
            for j, h in enumerate(hs):
                pos = H - len(hs) + j
                hist[i, pos] = z_all[key_to_i[h["text"]]]
                roles[i, pos] = 0 if h["role"] == "user" else 1
                valid[i, pos] = True
        cache = {
            "target_mean": target,
            "target_orig": target,
            "target_views": target.unsqueeze(1),
            "hist_latents": hist,
            "hist_roles": roles,
            "hist_valid": valid,
            "z_prev": hist[:, -1],
            "latent_mean": latent_mean,
            "latent_scale": latent_scale,
            "standardized": True,
        }
        torch.save(cache, out_dir / f"{sp}.pt")
        log(f"cached {sp}: n={n} history={H} state_dim={D} valid_mean={valid.float().sum(-1).mean():.2f}")
    (out_dir / "meta.json").write_text(json.dumps({
        "splits": {k: len(v) for k, v in rows_by.items()}, "history": H, "state_dim": D,
        "ae": str(args.ae), "ae_config": ck.get("config"), "unique_texts": len(keys),
        "standardized": True, "latent_stats_source": "train_target_mean_std",
    }, indent=2))


if __name__ == "__main__":
    main()
