"""Evaluate CFM latent predictor: oracle, CFM (CFG 1.0/1.5), shuffled-history, unconditional."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import textwrap
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from .lcm_ae import load_ae, load_t5_tokenizer
from .lcm_metrics import summarize_reconstruction, words
from .lcm_flow import load_flow
from .real_data import read_jsonl
from .real_eval import _perm, _safe_text

LM_NAME = "HuggingFaceTB/SmolLM2-135M"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def side_by_side(titles: list[str], texts: list[str], width: int = 40, max_chars: int = 260) -> None:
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


def latent_stats(z: torch.Tensor, z_real_std: torch.Tensor, latent_mean: torch.Tensor | None,
                 latent_scale: torch.Tensor | None, prefix: str = "") -> dict[str, Any]:
    zf = z.float()
    rf = z_real_std.float()
    norms = zf.norm(dim=-1)
    rn = rf.norm(dim=-1)
    out = {
        f"{prefix}norm_mean": float(norms.mean()),
        f"{prefix}norm_std": float(norms.std(unbiased=False)),
        f"{prefix}real_norm_mean": float(rn.mean()),
        f"{prefix}real_norm_std": float(rn.std(unbiased=False)),
        f"{prefix}norm_mean_ratio": float(norms.mean() / rn.mean().clamp_min(1e-9)),
        f"{prefix}norm_std_ratio": float(norms.std(unbiased=False) / rn.std(unbiased=False).clamp_min(1e-9)),
        f"{prefix}per_dim_std_mean": float(zf.std(dim=0).mean()),
        f"{prefix}real_per_dim_std_mean": float(rf.std(dim=0).mean()),
        f"{prefix}dim_mean_abs": float(zf.mean(dim=0).abs().mean()),
        f"{prefix}norm_within_20pct_frac": float(((norms - rn.mean()).abs() <= 0.2 * rn.mean()).float().mean()),
        f"{prefix}cosine_to_target": float(F.cosine_similarity(zf, rf, dim=-1).mean()),
        f"{prefix}finite": bool(torch.isfinite(zf).all().item()),
        f"{prefix}empty_fraction": float((norms < 1e-6).float().mean()),
    }
    if latent_mean is not None and latent_scale is not None:
        raw = zf * latent_scale.float().unsqueeze(0) + latent_mean.float().unsqueeze(0)
        rraw = rf * latent_scale.float().unsqueeze(0) + latent_mean.float().unsqueeze(0)
        on = raw.norm(dim=-1)
        ron = rraw.norm(dim=-1)
        out.update({
            f"{prefix}raw_norm_mean": float(on.mean()),
            f"{prefix}raw_norm_std": float(on.std(unbiased=False)),
            f"{prefix}raw_real_norm_mean": float(ron.mean()),
            f"{prefix}raw_real_norm_std": float(ron.std(unbiased=False)),
            f"{prefix}raw_norm_mean_ratio": float(on.mean() / ron.mean().clamp_min(1e-9)),
        })
    return out


@torch.no_grad()
def lm_fluency(texts: list[str], lm_tok, lm_model, device: torch.device,
               indices: list[int], batch_size: int = 16, max_length: int = 64) -> dict[str, float]:
    """Frozen SmolLM2-135M token NLL/perplexity as a fluency/grammaticality proxy."""
    pad = lm_tok.pad_token_id if lm_tok.pad_token_id is not None else lm_tok.eos_token_id
    total_nll = 0.0
    total_tok = 0
    empty = 0
    repeats = 0
    words_count = []
    for s in range(0, len(indices), batch_size):
        idxs = indices[s : s + batch_size]
        batch = [texts[i] if i < len(texts) else "" for i in idxs]
        empty += sum(not (t or "").strip() for t in batch)
        for t in batch:
            w = words(t)
            words_count.append(len(w))
            tri = [tuple(w[i : i + 3]) for i in range(max(0, len(w) - 2))]
            repeats += int(len(tri) != len(set(tri)))
        enc = lm_tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to(device)
        out = lm_model(**enc)
        logits = out.logits.float()[:, :-1].contiguous()
        labels = enc["input_ids"][:, 1:].clone()
        labels[enc["attention_mask"][:, 1:] == 0] = -100
        ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100, reduction="sum")
        ntok = int((labels != -100).sum().item())
        total_nll += float(ce.item())
        total_tok += ntok
    nll = total_nll / max(1, total_tok)
    return {
        "smollm_token_nll": nll,
        "smollm_perplexity": math.exp(min(nll, 20.0)),
        "empty_fraction": empty / max(1, len(indices)),
        "repeat3_fraction": repeats / max(1, len(indices)),
        "mean_words": sum(words_count) / max(1, len(words_count)),
        "tokens_scored": total_tok,
    }


@torch.no_grad()
def run_rollouts(args, flow, ae, t5tok, latent_mean, latent_scale, best_cfg: float, device) -> list[dict[str, Any]]:
    episodes = read_jsonl(Path(args.data_dir) / "episodes_val.jsonl")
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
    H = int(flow.history)
    D = flow.latent_dim
    out = []
    for ri, (ep, start) in enumerate(cands[:3]):
        beats = ep["beats"]
        init = [dict(b) for b in beats[max(0, start - H) : start]]
        history = list(init)
        steps = []
        for step in range(4):
            h = history[-H:]
            texts = [b["text"] for b in h]
            raw_z = ae.encode_texts(t5tok, texts, device, batch_size=8) if texts else torch.zeros((0, D))
            std_z = (raw_z - latent_mean) / latent_scale if len(texts) else torch.zeros((0, D))
            hl = torch.zeros((1, H, D), dtype=torch.float32)
            hv = torch.zeros((1, H), dtype=torch.bool)
            hr = torch.zeros((1, H), dtype=torch.long)
            for j, b in enumerate(h):
                pos = H - len(h) + j
                hl[0, pos] = std_z[j]
                hv[0, pos] = True
                hr[0, pos] = 0 if b.get("role") == "user" else 1
            z_std = flow.sample(hl, hv, hr, cfg_scale=best_cfg, steps=args.steps, solver=args.solver,
                                seed=args.eval_seed + 9000 + ri * 100 + step, batch_size=1, device=device)
            z_raw = z_std * latent_scale.unsqueeze(0) + latent_mean.unsqueeze(0)
            text = ae.decode_latent(z_raw, t5tok, max_new_tokens=args.max_new_tokens,
                                    num_beams=args.rollout_beams, batch_size=1, device=device)[0]
            steps.append({"beat": step + 1, "latent_norm_std": float(z_std.norm(dim=-1)[0]),
                          "text": text})
            history.append({"role": "assistant", "text": text})
        out.append({
            "dataset": ep.get("dataset"), "conversation_id": ep.get("conversation_id"),
            "start_beat_index": start,
            "initial_history": [b["text"] for b in init[-3:]],
            "steps": steps,
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--latents", type=Path, default=Path("data/lcm_sentence/latents"))
    p.add_argument("--run", type=Path, default=Path("runs/lcm_flow_matching"))
    p.add_argument("--ae", type=Path, default=Path("runs/lcm_sentence_ae/ae_best.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/lcm_flow_matching/eval.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--solver", choices=("heun", "euler"), default="heun")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--decode-beams", type=int, default=1)
    p.add_argument("--rollout-beams", type=int, default=4)
    p.add_argument("--decode-batch", type=int, default=32)
    p.add_argument("--fluency-samples", type=int, default=200)
    p.add_argument("--decode-limit", type=int, default=0, help="Debug only: evaluate first N records")
    p.add_argument("--no-fluency", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    data_dir, run = Path(args.data_dir), Path(args.run)
    t5tok = load_t5_tokenizer()
    ae, ae_ck = load_ae(args.ae, device)
    flow, flow_ck = load_flow(run / "cfm_best.pt", device)
    log(f"loaded frozen AE {args.ae} (latent {ae.latent_dim}) and CFM {run / 'cfm_best.pt'} "
        f"params={sum(q.numel() for q in flow.parameters()):,} config={flow_ck.get('config')}")
    mtok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    mbackbone = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device).eval()
    for q in mbackbone.parameters():
        q.requires_grad_(False)
    lm_tok = None
    lm_model = None
    if not args.no_fluency:
        lm_tok = AutoTokenizer.from_pretrained(LM_NAME)
        if lm_tok.pad_token_id is None:
            lm_tok.pad_token = lm_tok.eos_token
        lm_model = AutoModelForCausalLM.from_pretrained(LM_NAME, dtype=torch.bfloat16).to(device).eval()
        for q in lm_model.parameters():
            q.requires_grad_(False)
        log(f"loaded fluency proxy {LM_NAME} (SmolLM2-135M, bf16)")
    report = {
        "meta": {
            "ae": str(args.ae), "ae_config": ae_ck.get("config"),
            "cfm": str(run / "cfm_best.pt"), "cfm_config": flow_ck.get("config"),
            "cfm_params": sum(q.numel() for q in flow.parameters()),
            "solver": args.solver, "steps": args.steps, "eval_seed": args.eval_seed,
            "decode_beams": args.decode_beams, "max_new_tokens": args.max_new_tokens,
            "fluency_samples": args.fluency_samples,
        },
        "splits": {},
    }
    val_decodes_store = None
    val_rows_store = None
    for sp, fname in (("val", "records_val.jsonl"), ("ood", "records_ood.jsonl")):
        rows = read_jsonl(data_dir / fname)
        cache = torch.load(Path(args.latents) / f"{sp}.pt", map_location="cpu", weights_only=False)
        if args.decode_limit:
            n0 = len(cache["target_mean"])
            rows = rows[: args.decode_limit]
            cache = {k: (v[: args.decode_limit] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == n0 else v)
                     for k, v in cache.items()}
        n = len(rows)
        hl = cache["hist_latents"].float()
        hv = cache["hist_valid"].bool()
        hr = cache["hist_roles"].long()
        z_real = cache["target_mean"].float()
        latent_mean = cache.get("latent_mean")
        latent_scale = cache.get("latent_scale")
        seed = args.eval_seed + (1000 if sp == "val" else 2000)
        perm_shuf = _perm(n, args.eval_seed + (50 if sp == "val" else 60))
        hl_shuf, hv_shuf, hr_shuf = hl[perm_shuf], hv[perm_shuf], hr[perm_shuf]

        modes_std: dict[str, torch.Tensor] = {"oracle": z_real}
        for cfg in (1.0, 1.5):
            t0 = time.time()
            modes_std[f"cfm_cfg{cfg:.1f}"] = flow.sample(
                hl, hv, hr, cfg_scale=cfg, steps=args.steps, solver=args.solver,
                seed=seed, batch_size=512, device=device,
            )
            log(f"{sp} sampled cfm_cfg{cfg:.1f} in {time.time()-t0:.1f}s")
        modes_std["shuffled_history_cfg1.0"] = flow.sample(
            hl_shuf, hv_shuf, hr_shuf, cfg_scale=1.0, steps=args.steps, solver=args.solver,
            seed=seed, batch_size=512, device=device,
        )
        modes_std["shuffled_history_cfg1.5"] = flow.sample(
            hl_shuf, hv_shuf, hr_shuf, cfg_scale=1.5, steps=args.steps, solver=args.solver,
            seed=seed, batch_size=512, device=device,
        )
        modes_std["unconditional_zero_context"] = flow.sample(
            hl, hv, hr, cfg_scale=1.0, steps=args.steps, solver=args.solver,
            seed=seed, batch_size=512, device=device, unconditional=True,
        )
        decoded = {}
        metrics = {}
        lstats = {}
        origs = [r["target"] for r in rows]
        subset = _perm(n, args.eval_seed + 17).tolist()[: min(args.fluency_samples, n)]
        for name, z_std in modes_std.items():
            if name == "oracle":
                z_raw = z_std * latent_scale.float().unsqueeze(0) + latent_mean.float().unsqueeze(0)
            else:
                z_raw = z_std.float() * latent_scale.float().unsqueeze(0) + latent_mean.float().unsqueeze(0)
            t0 = time.time()
            texts = ae.decode_latent(z_raw, t5tok, max_new_tokens=args.max_new_tokens,
                                     num_beams=args.decode_beams, batch_size=args.decode_batch, device=device)
            decoded[name] = texts
            m = summarize_reconstruction(texts, origs, mtok, mbackbone, device)
            if lm_model is not None and len(subset) > 0:
                m.update(lm_fluency(texts, lm_tok, lm_model, device, subset))
            metrics[name] = m
            lstats[name] = latent_stats(z_std, z_real, latent_mean, latent_scale)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"{sp} {name}: decoded {n} in {time.time()-t0:.0f}s | bleu={m['bleu']:.4f} "
                f"rougeL={m['rouge_l_f1']:.4f} sem={m['semantic_cosine_mean']:.4f} "
                f"norm_ratio={lstats[name]['norm_mean_ratio']:.2f} "
                + (f"ppl={m['smollm_perplexity']:.2f}" if 'smollm_perplexity' in m else ""))
        report["splits"][sp] = {
            "n": n, "decoding": metrics, "latent_stats": lstats,
            "real_latent_stats": latent_stats(z_real, z_real, latent_mean, latent_scale),
        }
        if sp == "val":
            val_decodes_store = decoded
            val_rows_store = rows
    # Choose best predicted CFG on val (semantic cosine, then ROUGE-L) for examples/rollouts.
    vm = report["splits"]["val"]["decoding"]
    best_name = max(("cfm_cfg1.0", "cfm_cfg1.5"),
                    key=lambda k: (vm[k]["semantic_cosine_mean"], vm[k]["rouge_l_f1"]))
    best_cfg = 1.0 if best_name.endswith("1.0") else 1.5
    report["meta"]["best_cfg_by_val_semantic"] = best_cfg
    log(f"selected CFG={best_cfg} for examples/rollouts (by val semantic cosine)")

    # Same 5 val examples as the prior LCM branch if available; otherwise deterministic safe val rows.
    prev_paths = [Path("reports/lcm_sentence_ae_eval.json"), Path("runs/lcm_sentence_ae/eval.json")]
    idxs = []
    for pp in prev_paths:
        if pp.exists():
            try:
                prev = json.loads(pp.read_text())
                idxs = [int(e["index"]) for e in prev.get("examples_val", [])][:5]
                if len(idxs) == 5:
                    log(f"reusing previous 5 val example indices {idxs} from {pp}")
                    break
            except Exception:
                idxs = []
    if len(idxs) != 5:
        for i, r in enumerate(val_rows_store):
            if _safe_text(r["target"]) and _safe_text(r.get("system_excerpt")):
                idxs.append(i)
            if len(idxs) >= 5:
                break
    examples = []
    print("\n=== 5 SIDE-BY-SIDE VAL EXAMPLES (History -> Target -> Oracle -> CFM Predicted) ===")
    for j, i in enumerate(idxs):
        if i >= len(val_rows_store):
            continue
        r = val_rows_store[i]
        ex = {
            "index": i, "conversation_id": r.get("conversation_id"),
            "history": [h["text"] for h in r["history"][-3:]],
            "target": r["target"],
            "oracle": val_decodes_store["oracle"][i],
            "cfm_predicted": val_decodes_store[best_name][i],
            "best_cfg": best_cfg,
            "decoded": {k: v[i] for k, v in val_decodes_store.items()},
        }
        examples.append(ex)
        print(f"\n[example {j+1}] idx={i} conv={r.get('conversation_id')}")
        side_by_side(["HISTORY", "TARGET", "ORACLE", f"CFM PRED (cfg={best_cfg})"],
                     [" || ".join(r["history"][-3:][k]["text"] for k in range(len(r["history"][-3:]))) if r["history"] else "",
                      r["target"], ex["oracle"], ex["cfm_predicted"]])
    report["examples_val"] = examples

    val_cache = torch.load(Path(args.latents) / "val.pt", map_location="cpu", weights_only=False)
    log(f"running 3 autonomous 4-beat re-encoded rollouts with CFG={best_cfg}")
    rolls = run_rollouts(args, flow, ae, t5tok, val_cache["latent_mean"].float(),
                         val_cache["latent_scale"].float(), best_cfg, device)
    report["rollouts"] = rolls
    print("\n=== 3 AUTONOMOUS 4-BEAT RE-ENCODED ROLLOUTS ===")
    for ri, ro in enumerate(rolls, 1):
        print(f"[rollout {ri}] conv={ro['conversation_id']} start={ro['start_beat_index']}")
        for h in ro["initial_history"]:
            print("  init:", h[:150])
        for s in ro["steps"]:
            print(f"  beat {s['beat']} | z_norm={s['latent_norm_std']:.2f} | {s['text'][:300]}")
    # Control ordering summary (BLEU-1 is the informative BLEU variant here; BLEU-4 is ~0 for all CFM modes).
    summary = {}
    for sp in ("val", "ood"):
        dec = report["splits"][sp]["decoding"]
        best_cfm = f"cfm_cfg{best_cfg:.1f}"
        ctrl = ["shuffled_history_cfg1.0", "shuffled_history_cfg1.5", "unconditional_zero_context"]
        summary[sp] = {
            "best_cfg": best_cfg,
            "cfm_vs_controls": {
                c: {
                    "bleu1": dec[best_cfm]["bleu1"] > dec[c]["bleu1"],
                    "bleu": dec[best_cfm]["bleu"] > dec[c]["bleu"],
                    "bleu4": dec[best_cfm]["bleu4"] > dec[c]["bleu4"],
                    "rouge_l": dec[best_cfm]["rouge_l_f1"] > dec[c]["rouge_l_f1"],
                    "semantic_cosine": dec[best_cfm]["semantic_cosine_mean"] > dec[c]["semantic_cosine_mean"],
                } for c in ctrl
            },
            "all_cfgs_vs_controls_bleu1_rouge_sem": {
                cf: {c: {
                    "bleu1": dec[cf]["bleu1"] > dec[c]["bleu1"],
                    "rouge_l": dec[cf]["rouge_l_f1"] > dec[c]["rouge_l_f1"],
                    "semantic_cosine": dec[cf]["semantic_cosine_mean"] > dec[c]["semantic_cosine_mean"],
                } for c in ctrl} for cf in ("cfm_cfg1.0", "cfm_cfg1.5")
            },
        }
    report["control_ordering"] = summary
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    log(f"wrote {args.out}")


if __name__ == "__main__":
    main()
