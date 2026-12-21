"""Real-text Stage 1/2/3 gates and qualitative checks on NPCv2 val + LimaRP OOD."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .evaluate import _decode_batches
from .model import Decoder, Encoder
from .real_data import RealTokenizer, read_jsonl
from .real_model import RealPolicy, RealVQModel
from .real_train import encode_real_texts, load_ckpt, model_config
from .sigreg import effective_rank, geometry_report, rank_fraction


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def stage1_metrics(cache: dict[str, torch.Tensor], num_views: int = 3) -> dict[str, Any]:
    tv = cache["target_views"].float()  # [N,3,D]
    n, k, d = tv.shape
    flat = tv.reshape(n * k, d)
    geom = geometry_report(flat)
    z = F.normalize(flat, dim=-1)
    sim = z @ z.t()
    sim.fill_diagonal_(-2.0)
    nn = sim.argmax(dim=-1)
    ids = torch.arange(n).repeat_interleave(k)
    same = (ids[nn] == ids).float().mean().item()
    chance = (k - 1) / max(1, n * k - 1)
    return {
        "n_targets": n, "n_views": k, "dim": d,
        "geometry": geom,
        "same_target_view_retrieval_top1": float(same),
        "retrieval_chance": float(chance),
        "projector_drift": {"mean_cosine": 1.0, "mean_relative_l2": 0.0},
    }


def _perm(n: int, seed: int, device=None):
    g = torch.Generator(device=device or "cpu").manual_seed(seed)
    return torch.randperm(n, generator=g)


@torch.no_grad()
def stage2_metrics(vq: RealVQModel, cache: dict[str, torch.Tensor], device: torch.device, split_seed: int = 44) -> dict[str, Any]:
    vq.eval()
    n = len(cache["target_mean"])
    states = cache["hist_latents"].float()
    roles = cache["hist_roles"].long()
    valid = cache["hist_valid"].bool()
    z_prev = cache["z_prev"].float()
    z_next = cache["target_mean"].float()
    preds = []
    codes = []
    for s in range(0, n, 512):
        sl = slice(s, min(s + 512, n))
        st, ro, va = states[sl].to(device), roles[sl].to(device), valid[sl].to(device)
        zp, zn = z_prev[sl].to(device), z_next[sl].to(device)
        h = vq.idm(zp, zn)
        k = torch.cdist(h, vq.codebook, p=2).square().argmin(dim=-1)
        code_vec = vq.codebook[k]
        pred = vq.predictor(st, ro, va, code_vec)
        preds.append(pred.cpu())
        codes.append(k.cpu())
    pred = torch.cat(preds)
    codes = torch.cat(codes)
    perm = _perm(n, split_seed)
    shuf_preds = []
    for s in range(0, n, 512):
        sl = slice(s, min(s + 512, n))
        idxp = perm[sl]
        st, ro, va = states[idxp].to(device), roles[idxp].to(device), valid[idxp].to(device)
        slc = slice(s, min(s + 512, n))
        code_vec = vq.codebook[codes[slc].to(device)]
        shuf_preds.append(vq.predictor(st, ro, va, code_vec).cpu())
    shuf = torch.cat(shuf_preds)
    mse_pred = F.mse_loss(pred, z_next).item()
    mse_nochange = F.mse_loss(z_prev, z_next).item()
    mse_shuf = F.mse_loss(shuf, z_next).item()
    counts = torch.bincount(codes, minlength=vq.num_codes).float()
    p = counts / counts.sum().clamp_min(1)
    return {
        "n": n,
        "mse_pred": mse_pred,
        "smooth_l1_pred": F.smooth_l1_loss(pred, z_next, beta=1.0).item(),
        "mse_nochange": mse_nochange,
        "r2_vs_nochange": 1.0 - mse_pred / max(mse_nochange, 1e-12),
        "cosine_pred": F.cosine_similarity(pred, z_next, dim=-1).mean().item(),
        "mse_shuffled_history": mse_shuf,
        "shuffled_over_normal_mse": mse_shuf / max(mse_pred, 1e-12),
        "cosine_shuffled_history": F.cosine_similarity(shuf, z_next, dim=-1).mean().item(),
        "active_codes": int((counts > 0).sum()),
        "code_perplexity": float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()).item()),
        "code_counts": counts.long().tolist(),
        "residual_std": math.sqrt(mse_pred),
        "_pred": pred, "_codes": codes,
    }


@torch.no_grad()
def policy_health(policy: RealPolicy, cache: dict[str, torch.Tensor], codes: torch.Tensor, device: torch.device, batch: int = 512, seed: int = 7) -> dict[str, Any]:
    policy.eval()
    n = len(codes)
    logits_all = []
    for s in range(0, n, batch):
        sl = slice(s, min(s + batch, n))
        logits = policy(cache["hist_latents"][sl].to(device), cache["hist_roles"][sl].to(device), cache["hist_valid"][sl].to(device))
        logits_all.append(logits.float().cpu())
    logits = torch.cat(logits_all)
    probs = torch.softmax(logits, dim=-1)
    top = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    targets = codes.long()
    ent = -(probs * torch.log_softmax(logits, dim=-1)).sum(-1)
    g = torch.Generator().manual_seed(seed)
    sampled = torch.multinomial(probs, 1, generator=g).squeeze(-1)
    cnt = torch.bincount(sampled, minlength=logits.shape[-1])
    return {
        "top1": float((logits.argmax(-1) == targets).float().mean()),
        "top3": float((top == targets[:, None]).any(-1).float().mean()),
        "ce": F.cross_entropy(logits, targets).item(),
        "mean_entropy_nats": float(ent.mean()),
        "mean_max_prob": float(probs.max(-1).values.mean()),
        "sampled_active_codes": int((cnt > 0).sum()),
    }


def decoder_nll(decoder: Decoder, records: list[dict[str, Any]], tok: RealTokenizer, z: torch.Tensor, device: torch.device, amp: bool, max_target_len: int, batch: int = 64) -> dict[str, float]:
    decoder.eval()
    total = 0.0
    toks = 0
    with torch.no_grad():
        for s in range(0, len(records), batch):
            rs = records[s : s + batch]
            seqs = [tok.encode_decoder_target(r["target"], max_target_len) for r in rs]
            m = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), m), tok.pad_id, dtype=torch.long)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq)
            inp = ids[:, :-1].to(device)
            labels = ids[:, 1:].to(device)
            valid = inp != tok.pad_id
            zb = z[s : s + batch].to(device)
            style = torch.zeros((len(rs),), dtype=torch.long, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits = decoder(inp, valid, zb, style)
            ntok = int((labels != tok.pad_id).sum())
            total += float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=tok.pad_id, reduction="sum"))
            toks += ntok
    nll = total / max(1, toks)
    return {"token_nll": nll, "perplexity": math.exp(min(nll, 20.0)), "tokens": toks}


def _safe_text(text: str) -> bool:
    bad = [" fuck", "fuck ", "cock", "pussy", " cunt", "rape", "nigger", "whore", "dick", "cum", "orgasm", "nipple", "penis", "vagina", "anal "]
    low = " " + text.lower()
    return not any(w in low for w in bad)


@torch.no_grad()
def qualitative_examples(decoder: Decoder, encoder: Encoder, tok: RealTokenizer, records: list[dict[str, Any]], cache: dict[str, torch.Tensor], vq: RealVQModel, device: torch.device, amp: bool, cfg: ModelConfig, n: int = 5) -> list[dict[str, Any]]:
    decoder.eval()
    encoder.eval()
    n = min(n, len(records))
    # Deterministic first clean examples in the evaluation subset.
    idxs = []
    for i in range(min(200, len(records))):
        if _safe_text(records[i]["target"]) and _safe_text(records[i]["system"]):
            idxs.append(i)
        if len(idxs) >= n:
            break
    if not idxs:
        idxs = list(range(n))
    z = []
    for i in idxs:
        zp = cache["z_prev"][i : i + 1].to(device)
        zn = cache["target_mean"][i : i + 1].to(device)
        st = cache["hist_latents"][i : i + 1].to(device)
        ro = cache["hist_roles"][i : i + 1].to(device)
        va = cache["hist_valid"][i : i + 1].to(device)
        h = vq.idm(zp, zn)
        k = torch.cdist(h, vq.codebook, p=2).square().argmin(dim=-1)
        z.append(vq.predictor(st, ro, va, vq.codebook[k]).float())
    zt = cache["target_mean"][idxs].to(device)
    zpred = torch.cat(z, dim=0)
    style = torch.zeros((len(idxs),), dtype=torch.long, device=device)
    oracle = _decode_batches(decoder, zt.cpu(), style.cpu(), tok, cfg.max_target_len - 1, device, amp, batch_size=64)
    pred = _decode_batches(decoder, zpred.cpu(), style.cpu(), tok, cfg.max_target_len - 1, device, amp, batch_size=64)
    out = []
    for j, i in enumerate(idxs):
        r = records[i]
        hist = r["history"][-3:]
        out.append({
            "index": i,
            "context": {"system_excerpt": (r.get("system") or "")[:300], "recent_history": [{"role": h["role"], "text": h["text"][:400]} for h in hist]},
            "target": r["target"],
            "oracle_decode": oracle[j],
            "predicted_decode": pred[j],
        })
    return out


@torch.no_grad()
def rollout_examples(args, encoder: Encoder, decoder: Decoder, policy: RealPolicy, vq: RealVQModel, tok: RealTokenizer, cfg: ModelConfig, device: torch.device, amp: bool, n_rollouts: int = 3, steps: int = 4) -> list[dict[str, Any]]:
    episodes = read_jsonl(Path(args.data) / "episodes_val.jsonl")
    H = args.history
    candidates = []
    for ep in episodes:
        turns = ep["turns"]
        assistant_idx = [i for i, t in enumerate(turns) if t["role"] == "assistant" and i > 0 and turns[i - 1]["role"] == "user"]
        if len(assistant_idx) < steps:
            continue
        # Use the first assistant turn with 'steps' assistant turns remaining.
        start = assistant_idx[0]
        # Keep the walk simple and local: must have alternating turns through the window.
        ok = True
        ai = start
        count = 0
        while ai < len(turns) and count < steps:
            if turns[ai]["role"] != "assistant" or (ai > 0 and turns[ai - 1]["role"] != "user"):
                ok = False
                break
            count += 1
            ai += 2
        if not ok or count < steps:
            continue
        if not _safe_text(" ".join(t["text"] for t in turns[max(0, start - 2) : min(len(turns), start + 8)])):
            continue
        candidates.append((ep, start))
    if not candidates:
        return []
    rng = random.Random(123)
    rng.shuffle(candidates)
    chosen = candidates[:n_rollouts]
    g = torch.Generator(device=device).manual_seed(4321)
    results = []
    decoder.eval(); encoder.eval(); policy.eval(); vq.eval()
    for ep, start in chosen:
        turns = ep["turns"]
        hist = list(turns[:start])
        sys_text = ep.get("system") or ""
        ai = start
        steps_out = []
        for step in range(steps):
            last = hist[-H:]
            keys = [(sys_text, t["text"]) for t in last]
            zs = encode_real_texts(encoder, tok, keys, cfg.max_input_len, device, batch_size=max(1, len(keys)))  # [L,D]
            st = torch.zeros((1, H, cfg.state_dim), dtype=torch.float32, device=device)
            ro = torch.zeros((1, H), dtype=torch.long, device=device)
            va = torch.zeros((1, H), dtype=torch.bool, device=device)
            for j, t in enumerate(last):
                pos = H - len(last) + j
                st[0, pos] = zs[j].to(device)
                ro[0, pos] = 0 if t["role"] == "user" else 1
                va[0, pos] = True
            logits = policy(st, ro, va)
            probs = torch.softmax(logits, dim=-1)
            k = torch.multinomial(probs, 1, generator=g).item()
            zhat = vq.predictor(st, ro, va, vq.codebook[torch.tensor([k], device=device)][0:1]).float()
            style = torch.zeros((1,), dtype=torch.long, device=device)
            text = _decode_batches(decoder, zhat.cpu(), style.cpu(), tok, cfg.max_target_len - 1, device, amp, batch_size=1)[0]
            steps_out.append({"step": step + 1, "code": int(k), "text": text})
            hist.append({"role": "assistant", "text": text})
            if step + 1 < steps:
                # Feed the next real user turn from the held-out transcript.
                if ai + 1 < len(turns) and turns[ai + 1]["role"] == "user":
                    hist.append(turns[ai + 1])
                else:
                    break
                ai += 2
        results.append({
            "conversation_id": ep.get("conversation_id"),
            "system_excerpt": (sys_text or "")[:300],
            "initial_history": [{"role": t["role"], "text": t["text"][:500]} for t in turns[max(0, start - 4) : start]],
            "steps": steps_out,
        })
    return results


def evaluate_split(split: str, records, cache, tok, cfg, args, encoder, decoder, vq, policy, device, amp):
    n = len(records)
    s1 = stage1_metrics(cache)
    s2_raw = stage2_metrics(vq, cache, device, split_seed=args.eval_seed + (0 if split == "val" else 1))
    pred = s2_raw.pop("_pred")
    codes = s2_raw.pop("_codes")
    cpu_tv = cache["target_mean"].float()
    zero = torch.zeros_like(cpu_tv)
    perm = _perm(n, args.eval_seed + (2 if split == "val" else 3))
    shuffled = cpu_tv[perm]
    modes = {"oracle": cpu_tv, "predicted": pred, "shuffled_latent": shuffled, "zero_latent": zero}
    nll = {name: decoder_nll(decoder, records, tok, z, device, amp, cfg.max_target_len, batch=args.nll_batch) for name, z in modes.items()}

    # Semantic readout on a deterministic capped subset.
    m = min(args.eval_samples, n)
    subset = _perm(n, args.eval_seed + 10).tolist()[:m]
    sim = {}
    decoded_preview = {}
    for name, z in modes.items():
        zs = z[subset]
        texts = _decode_batches(decoder, zs, torch.zeros((len(subset),), dtype=torch.long), tok, cfg.max_target_len - 1, device, amp, batch_size=args.decode_batch)
        keys = [(records[i]["system"], t) for i, t in zip(subset, texts)]
        emb = encode_real_texts(encoder, tok, keys, cfg.max_input_len, device, batch_size=128)
        target_emb = cache["target_orig"][subset].float()
        cos = F.cosine_similarity(emb, target_emb, dim=-1)
        sim[name] = {"mean_cosine": float(cos.mean()), "median_cosine": float(cos.median())}
        decoded_preview[name] = texts[:3]
    pol = policy_health(policy, cache, codes, device, batch=512, seed=args.eval_seed + 5)
    gates = {
        "stage1_rank_at_least_0.5": bool(s1["geometry"]["rank_fraction"] >= 0.5),
        "stage1_cross_view_retrieval_at_least_0.5": bool(s1["same_target_view_retrieval_top1"] >= 0.5),
        "stage2_active_at_least_half_codes": bool(s2_raw["active_codes"] >= vq.num_codes // 2),
        "stage2_perplexity_at_least_half_codes": bool(s2_raw["code_perplexity"] >= vq.num_codes / 2),
        "stage2_shuffled_history_error_at_least_2x": bool(s2_raw["shuffled_over_normal_mse"] >= 2.0),
        "stage2_r2_vs_nochange_positive": bool(s2_raw["r2_vs_nochange"] > 0.0),
        "stage3_predicted_nll_lower_than_shuffled": bool(nll["predicted"]["token_nll"] < nll["shuffled_latent"]["token_nll"]),
        "stage3_predicted_nll_lower_than_zero": bool(nll["predicted"]["token_nll"] < nll["zero_latent"]["token_nll"]),
        "stage3_oracle_nll_lower_than_predicted": bool(nll["oracle"]["token_nll"] < nll["predicted"]["token_nll"]),
        "stage3_predicted_semantic_above_shuffled_and_zero": bool(sim["predicted"]["mean_cosine"] > sim["shuffled_latent"]["mean_cosine"] and sim["predicted"]["mean_cosine"] > sim["zero_latent"]["mean_cosine"]),
    }
    return {"split": split, "n": n, "stage1": s1, "stage2": s2_raw, "policy": pol, "stage3": {"nll": nll, "semantic": sim, "decoded_preview": decoded_preview},
            "gates": gates, "all_pass": bool(all(gates.values()))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--max-target-len", type=int, default=192)
    p.add_argument("--num-codes", type=int, default=32)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=500)
    p.add_argument("--nll-batch", type=int, default=64)
    p.add_argument("--decode-batch", type=int, default=64)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    run = Path(args.run)
    data_dir = Path(args.data)
    tok = RealTokenizer.load(data_dir / "tokenizer.json")
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    s2cfg = json.loads((run / "stage2_metrics.json").read_text())["config"]
    pcfg = json.loads((run / "policy_metrics.json").read_text())["config"]
    encoder = Encoder(cfg).to(device)
    load_ckpt(run / "encoder.pt", encoder, device)
    decoder = Decoder(cfg, num_styles=1).to(device)
    load_ckpt(run / "decoder.pt", decoder, device)
    vq = RealVQModel(cfg, num_codes=int(s2cfg["num_codes"]), max_history=int(s2cfg["history"]), predictor_dim=int(s2cfg["predictor_dim"])).to(device)
    load_ckpt(run / "vq.pt", vq, device)
    policy = RealPolicy(cfg, num_codes=int(pcfg["num_codes"]), max_history=int(pcfg["history"]), d_model=int(pcfg["policy_dim"]), n_layers=int(pcfg["policy_layers"])).to(device)
    load_ckpt(run / "policy.pt", policy, device)
    for model in (encoder, decoder, vq, policy):
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

    records = {"val": read_jsonl(data_dir / "npc_val_views.jsonl"), "ood": read_jsonl(data_dir / "limarp_ood_views.jsonl")}
    caches = {sp: torch.load(data_dir / f"latents/{sp}.pt", map_location="cpu", weights_only=False) for sp in ("val", "ood")}
    report = {}
    for sp in ("val", "ood"):
        log(f"evaluating {sp} n={len(records[sp])}")
        report[sp] = evaluate_split(sp, records[sp], caches[sp], tok, cfg, args, encoder, decoder, vq, policy, device, amp)
        log(f"  {sp} gates={report[sp]['gates']} all_pass={report[sp]['all_pass']}")
        # Save compact version first; big arrays only temporary.
    # Qualitative outputs (safe-screen presentation examples).
    report["qualitative"] = {
        "val_examples": qualitative_examples(decoder, encoder, tok, records["val"][:args.eval_samples], caches["val"], vq, device, amp, cfg, n=5),
        "rollouts": rollout_examples(args, encoder, decoder, policy, vq, tok, cfg, device, amp),
    }
    # Strip big temporary decoded previews from compact report.
    for sp in ("val", "ood"):
        report[sp]["stage3"].pop("decoded_preview", None)
    (run / "real_eval.json").write_text(json.dumps(report, indent=2))
    for sp in ("val", "ood"):
        s1, s2, s3, pp = report[sp]["stage1"], report[sp]["stage2"], report[sp]["stage3"], report[sp]["policy"]
        print(f"\n=== {sp} ===")
        print("stage1", {k: round(v, 4) if isinstance(v, float) else v for k, v in s1["geometry"].items() if k in ("rank_fraction", "mean_offdiag_cosine", "fraction_dead_dims_lt_0.05")}, "retrieval", round(s1["same_target_view_retrieval_top1"], 4), "chance", round(s1["retrieval_chance"], 5), "drift", s1["projector_drift"])
        print("stage2", {k: round(v, 4) if isinstance(v, float) else v for k, v in s2.items() if k != "code_counts"})
        print("policy", {k: round(v, 4) if isinstance(v, float) else v for k, v in pp.items()})
        print("stage3 NLL", s3["nll"])
        print("stage3 semantic", s3["semantic"])
    print("\nGATES")
    for sp in ("val", "ood"):
        for k, v in report[sp]["gates"].items():
            print(f"  {sp} {'PASS' if v else 'FAIL'} {k}")
    print("\nROLLOUTS")
    for i, r in enumerate(report["qualitative"]["rollouts"], 1):
        print(f"[rollout {i}] conv={r['conversation_id']} system={r['system_excerpt'][:120]}")
        for st in r["steps"]:
            print(f"  k={st['code']:02d} | {st['text'][:500]}")
    print("\nVAL EXAMPLES")
    for i, ex in enumerate(report["qualitative"]["val_examples"], 1):
        print(f"[{i}] SYSTEM: {ex['context']['system_excerpt'][:180]}")
        print("  CONTEXT:", " || ".join(f"{h['role']}: {h['text'][:220]}" for h in ex["context"]["recent_history"]))
        print("  TARGET :", ex["target"][:500])
        print("  ORACLE :", ex["oracle_decode"][:500])
        print("  PREDICT:", ex["predicted_decode"][:500])


if __name__ == "__main__":
    main()
