"""Stage 2 end-to-end evaluation: Oracle / Predicted / Shuffled / Zero latent decoding."""

from __future__ import annotations

import argparse
import json
import random
import textwrap
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .config import ModelConfig
from .lcm_ae import load_ae, load_t5_tokenizer
from .lcm_metrics import summarize_reconstruction
from .real_data import read_jsonl
from .real_eval import _perm, _safe_text, policy_health, stage2_metrics
from .real_model import RealPolicy, RealVQModel


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def side_by_side(titles: list[str], texts: list[str], width: int = 38, max_chars: int = 240) -> None:
    cols = []
    for title, text in zip(titles, texts):
        t = " ".join((text or "").split())
        if len(t) > max_chars:
            t = t[:max_chars] + " ..."
        lines = textwrap.wrap(t, width=width) or [""]
        cols.append([title] + lines)
    height = max(len(c) for c in cols)
    print(" | ".join((c[0] if c else "").ljust(width) for c in cols))
    print("-+-".join("-" * width for _ in cols))
    for row in range(1, height):
        print(" | ".join((c[row] if row < len(c) else "").ljust(width) for c in cols))


@torch.no_grad()
def rollouts(args, ae, tok, vq, policy, device, data_dir: Path, latent_mean, latent_scale) -> list[dict[str, Any]]:
    episodes = read_jsonl(data_dir / "episodes_val.jsonl")
    cands = []
    for ep in episodes:
        beats = ep.get("beats") or []
        if len(beats) < 12:
            continue
        start = None
        for i, b in enumerate(beats):
            if b.get("role") == "assistant" and i >= 4 and i + 4 <= len(beats):
                start = i
                break
        if start is None:
            continue
        if not _safe_text(" ".join(b["text"] for b in beats[max(0, start - 8) : start])):
            continue
        cands.append((ep, start))
    rng = random.Random(args.eval_seed - 22)
    rng.shuffle(cands)
    H = args.history
    D = ae.latent_dim
    g = torch.Generator(device=device).manual_seed(args.eval_seed + 4321)
    out = []
    for ep, start in cands[:3]:
        beats = ep["beats"]
        history = [dict(b) for b in beats[max(0, start - H) : start]]
        steps = []
        for step in range(4):
            h = history[-H:]
            texts = [b["text"] for b in h]
            zs = ae.encode_texts(tok, texts, device, batch_size=8)
            if latent_mean is not None and latent_scale is not None:
                zs = (zs - latent_mean) / latent_scale
            st = torch.zeros((1, H, D), dtype=torch.float32, device=device)
            ro = torch.zeros((1, H), dtype=torch.long, device=device)
            va = torch.zeros((1, H), dtype=torch.bool, device=device)
            for j, b in enumerate(h):
                pos = H - len(h) + j
                st[0, pos] = zs[j].to(device)
                ro[0, pos] = 0 if b.get("role") == "user" else 1
                va[0, pos] = True
            logits = policy(st, ro, va)
            k = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g).item())
            zhat = vq.predictor(st, ro, va, vq.codebook[torch.tensor([k], device=device)]).float()
            if latent_mean is not None and latent_scale is not None:
                zhat = zhat * latent_scale.to(device) + latent_mean.to(device)
            text = ae.decode_latent(zhat, tok, max_new_tokens=args.max_new_tokens,
                                    num_beams=args.rollout_beams, batch_size=1, device=device)[0]
            steps.append({"beat": step + 1, "code": k, "text": text})
            history.append({"role": "assistant", "text": text})
        out.append({
            "dataset": ep.get("dataset"), "conversation_id": ep.get("conversation_id"),
            "start_beat_index": start,
            "initial_history": [b["text"] for b in beats[max(0, start - 3) : start]],
            "steps": steps,
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--run", type=Path, default=Path("runs/lcm_sentence_ae"))
    p.add_argument("--out", type=Path, default=Path("runs/lcm_sentence_ae/eval.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--num-beams", type=int, default=1)
    p.add_argument("--rollout-beams", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--decode-batch", type=int, default=64)
    p.add_argument("--decode-limit", type=int, default=0, help="Debug only: decode first N per split")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir, run = Path(args.data_dir), Path(args.run)
    t5tok = load_t5_tokenizer()
    ae, ae_ck = load_ae(run / "ae_best.pt", device)
    mtok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    mbackbone = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device).eval()
    for q in mbackbone.parameters():
        q.requires_grad_(False)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    s2cfg = json.loads((run / "stage2_metrics.json").read_text())["config"]
    pcfg = json.loads((run / "policy_metrics.json").read_text())["config"]
    vq = RealVQModel(cfg, num_codes=int(s2cfg["num_codes"]), max_history=int(s2cfg["history"]),
                     predictor_dim=int(s2cfg["predictor_dim"])).to(device)
    vq.load_state_dict(torch.load(run / "vq.pt", map_location=device, weights_only=True))
    policy = RealPolicy(cfg, num_codes=int(pcfg["num_codes"]), max_history=int(pcfg["history"]),
                        d_model=int(pcfg["policy_dim"]), n_layers=int(pcfg["policy_layers"])).to(device)
    policy.load_state_dict(torch.load(run / "policy.pt", map_location=device, weights_only=True))
    vq.eval(); policy.eval()
    report = {
        "meta": {
            "ae": str(run / "ae_best.pt"), "ae_config": ae_ck.get("config"),
            "history": args.history, "eval_seed": args.eval_seed,
            "decode_num_beams": args.num_beams, "decode_max_new_tokens": args.max_new_tokens,
        },
        "splits": {},
    }
    for sp, fname in (("val", "records_val.jsonl"), ("ood", "records_ood.jsonl")):
        rows = read_jsonl(data_dir / fname)
        cache = torch.load(data_dir / f"latents/{sp}.pt", map_location="cpu", weights_only=False)
        if args.decode_limit:
            rows = rows[: args.decode_limit]
            n_full = len(cache["target_mean"])
            cache = {k: (v[: args.decode_limit] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == n_full else v)
                     for k, v in cache.items()}
        n = len(rows)
        s2 = stage2_metrics(vq, cache, device, split_seed=args.eval_seed)
        pred = s2.pop("_pred"); codes = s2.pop("_codes")
        ph = policy_health(policy, cache, codes, device, batch=512, seed=args.eval_seed + 3)
        z_true = cache["target_mean"].float()
        latent_mean = cache.get("latent_mean")
        latent_scale = cache.get("latent_scale")
        if latent_mean is not None and latent_scale is not None:
            report["meta"].setdefault("standardized_latents", True)
        z_zero = torch.zeros_like(z_true)
        z_shuf = z_true[_perm(n, args.eval_seed + 2)]
        modes = {"oracle": z_true, "predicted": pred, "shuffled": z_shuf, "zero": z_zero}
        origs = [r["target"] for r in rows]
        decoded = {}
        metrics = {}
        for name, z in modes.items():
            t0 = time.time()
            z_dec = z
            if name != "zero" and latent_mean is not None and latent_scale is not None:
                # Decode in raw Stage 1 latent space; zero mode uses raw zero latent.
                z_dec = z.float() * latent_scale + latent_mean
            texts = ae.decode_latent(z_dec, t5tok, max_new_tokens=args.max_new_tokens,
                                     num_beams=args.num_beams, batch_size=args.decode_batch, device=device)
            decoded[name] = texts
            metrics[name] = summarize_reconstruction(texts, origs, mtok, mbackbone, device)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"{sp} {name} decoded n={n} in {time.time()-t0:.0f}s: bleu={metrics[name]['bleu']:.4f} "
                f"rougeL={metrics[name]['rouge_l_f1']:.4f} sem={metrics[name]['semantic_cosine_mean']:.4f}")
        report["splits"][sp] = {
            "n": n, "stage2": s2, "policy": ph,
            "decoding": metrics,
        }
        if sp == "val":
            report["_decoded_val"] = decoded
            report["_rows_val"] = rows
    # 5 side-by-side val examples (safe, prefer keyword-bearing targets).
    rows_val = report.pop("_rows_val")
    dec_val = report.pop("_decoded_val")
    idxs = []
    used_conv = set()
    for i, r in enumerate(rows_val):
        t = r["target"]
        cid = r.get("conversation_id")
        if (cid not in used_conv and _safe_text(t) and _safe_text(r["system_excerpt"])
                and any(k in t.lower() for k in ("nerd", "glasses", "bully"))):
            idxs.append(i)
            used_conv.add(cid)
        if len(idxs) >= 5:
            break
    if len(idxs) < 5:
        for i, r in enumerate(rows_val):
            if i in idxs or r.get("conversation_id") in used_conv:
                continue
            if _safe_text(r["target"]) and _safe_text(r["system_excerpt"]):
                idxs.append(i)
                used_conv.add(r.get("conversation_id"))
            if len(idxs) >= 5:
                break
    if len(idxs) < 5:
        for i, r in enumerate(rows_val):
            if i not in idxs and _safe_text(r["target"]):
                idxs.append(i)
            if len(idxs) >= 5:
                break
    examples = []
    print("\n=== 5 SIDE-BY-SIDE EXAMPLES (val) ===")
    for j, i in enumerate(idxs):
        r = rows_val[i]
        ex = {
            "index": i, "dataset": r.get("dataset"), "conversation_id": r.get("conversation_id"),
            "recent_history": [h["text"] for h in r["history"][-3:]],
            "target": r["target"],
            "decoded": {k: dec_val[k][i] for k in ("oracle", "predicted", "shuffled", "zero")},
        }
        examples.append(ex)
        print(f"\n[example {j+1}] idx={i} conv={r.get('conversation_id')}")
        for h in ex["recent_history"]:
            print("  HIST:", h[:220])
        print("  TARGET:", ex["target"][:220])
        side_by_side(["ORACLE", "PREDICTED", "SHUFFLED", "ZERO"],
                     [ex["decoded"][k] for k in ("oracle", "predicted", "shuffled", "zero")])
    report["examples_val"] = examples
    log("running 3 autonomous 4-beat rollouts")
    val_cache_for_stats = torch.load(data_dir / "latents/val.pt", map_location="cpu", weights_only=False)
    rolls = rollouts(args, ae, t5tok, vq, policy, device, data_dir,
                     val_cache_for_stats.get("latent_mean"), val_cache_for_stats.get("latent_scale"))
    report["rollouts"] = rolls
    print("\n=== 3 AUTONOMOUS 4-BEAT ROLLOUTS ===")
    for ri, ro in enumerate(rolls, 1):
        print(f"[rollout {ri}] conv={ro['conversation_id']} start={ro['start_beat_index']}")
        for h in ro["initial_history"]:
            print("  init:", h[:160])
        for s in ro["steps"]:
            print(f"  beat {s['beat']} k={s['code']:02d} | {s['text'][:300]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
