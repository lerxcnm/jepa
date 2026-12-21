"""Real-text gates for the pretrained-ear (MiniLM) + pretrained-mouth (SmolLM2) stack."""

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

from .config import ModelConfig
from .real_data import read_jsonl
from .real_ear import ProjectionHead, _minilm_batch, load_minilm
from .real_eval import _perm, _safe_text, policy_health, stage1_metrics, stage2_metrics
from .real_mouth import LLM_NAME, SmolMouth, encode_llm_targets
from .real_model import RealPolicy, RealVQModel


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_ckpt(path: Path, model: torch.nn.Module, device: torch.device) -> None:
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))


@torch.no_grad()
def encode_stage1(tok, backbone, head: ProjectionHead, keys: list[tuple[str, str]], device: torch.device, batch_size: int = 128) -> torch.Tensor:
    d = 128
    out = torch.empty((len(keys), d), dtype=torch.float32)
    order = sorted(range(len(keys)), key=lambda i: len(keys[i][0]) + len(keys[i][1]))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    for s in range(0, len(order), batch_size):
        idxs = order[s : s + batch_size]
        systems = [keys[i][0] for i in idxs]
        texts = [keys[i][1] for i in idxs]
        ids, mask = _minilm_batch(tok, systems, texts, 256, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            hs = backbone(input_ids=ids, attention_mask=mask).last_hidden_state.float()
        m = mask.float()
        feat = (hs * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1.0)
        z = head(feat).float().cpu()
        out[idxs] = z
    return out


@torch.no_grad()
def decoder_nll_smol(mouth: SmolMouth, records, tok, z: torch.Tensor, device, batch_size: int = 16) -> dict[str, float]:
    target_ids = encode_llm_targets(records, tok, 160)
    return mouth.nll(z.float(), target_ids, tok, device, batch_size=batch_size)


def _decodes_smol(mouth: SmolMouth, z: torch.Tensor, tok, device, max_new: int, do_sample: bool, seed: int = 1, batch: int = 16) -> list[str]:
    out = []
    g = torch.Generator(device=device).manual_seed(seed)
    for s in range(0, len(z), batch):
        ids = mouth.generate(z[s : s + batch].to(device), tok.eos_token_id, max_new, do_sample=do_sample,
                             temperature=0.8, top_p=0.9, repetition_penalty=1.15, generator=g if do_sample else None)
        out.extend(tok.batch_decode(ids, skip_special_tokens=True))
    return out


@torch.no_grad()
def qualitative(records, cache, vq, policy, mouth, device, args):
    n = min(5, len(records))
    idxs = []
    for i in range(min(args.eval_samples, len(records))):
        if _safe_text(records[i]["target"]) and _safe_text(records[i]["system"]):
            idxs.append(i)
        if len(idxs) >= n:
            break
    if not idxs:
        idxs = list(range(n))
    pred = []
    for i in idxs:
        zp = cache["z_prev"][i : i + 1].to(device)
        zn = cache["target_mean"][i : i + 1].to(device)
        st = cache["hist_latents"][i : i + 1].to(device)
        ro = cache["hist_roles"][i : i + 1].to(device)
        va = cache["hist_valid"][i : i + 1].to(device)
        k = vq.infer_codes(zp, zn)
        pred.append(vq.predictor(st, ro, va, vq.codebook[k]).float())
    zpred = torch.cat(pred, dim=0)
    ztrue = cache["target_mean"][idxs].to(device)
    oracle = _decodes_smol(mouth, ztrue, args.smol_tok, device, 120, True, seed=args.eval_seed, batch=5)
    predtxt = _decodes_smol(mouth, zpred, args.smol_tok, device, 120, True, seed=args.eval_seed + 1, batch=5)
    out = []
    for j, i in enumerate(idxs):
        r = records[i]
        out.append({
            "index": i,
            "context": {"system_excerpt": (r.get("system") or "")[:300], "recent_history": [{"role": h["role"], "text": h["text"][:400]} for h in r["history"][-3:]]},
            "target": r["target"][:700],
            "oracle_decode": oracle[j][:700],
            "predicted_decode": predtxt[j][:700],
        })
    return out


@torch.no_grad()
def rollouts(records_episodes, stage1_tok, backbone, head, policy, vq, mouth, device, args):
    episodes = read_jsonl(Path(args.data) / "episodes_val.jsonl")
    H = args.history
    cands = []
    for ep in episodes:
        turns = ep["turns"]
        ai = [i for i, t in enumerate(turns) if t["role"] == "assistant" and i > 0 and turns[i - 1]["role"] == "user"]
        if len(ai) < 4:
            continue
        start = ai[0]
        ok = True
        c = 0
        j = start
        while j < len(turns) and c < 4:
            if turns[j]["role"] != "assistant" or (j > 0 and turns[j - 1]["role"] != "user"):
                ok = False; break
            c += 1; j += 2
        if not ok or c < 4:
            continue
        if not _safe_text(" ".join(t["text"] for t in turns[max(0, start - 2) : min(len(turns), start + 8)])):
            continue
        cands.append((ep, start))
    if not cands:
        return []
    rng = random.Random(77); rng.shuffle(cands)
    g = torch.Generator(device=device).manual_seed(4321)
    out = []
    for ep, start in cands[:3]:
        turns = ep["turns"]
        hist = list(turns[:start])
        sys_text = ep.get("system") or ""
        ai = start
        steps = []
        for step in range(4):
            last = hist[-H:]
            zs = encode_stage1(stage1_tok, backbone, head, [(sys_text, t["text"]) for t in last], device, batch_size=32)
            st = torch.zeros((1, H, args.state_dim), dtype=torch.float32, device=device)
            ro = torch.zeros((1, H), dtype=torch.long, device=device)
            va = torch.zeros((1, H), dtype=torch.bool, device=device)
            for j, t in enumerate(last):
                pos = H - len(last) + j
                st[0, pos] = zs[j].to(device)
                ro[0, pos] = 0 if t["role"] == "user" else 1
                va[0, pos] = True
            logits = policy(st, ro, va)
            k = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g).item()
            zhat = vq.predictor(st, ro, va, vq.codebook[torch.tensor([k], device=device)]).float()
            # Qualitative rollouts use mild sampling as requested.
            txt_s = mouth.generate(zhat, args.smol_tok.eos_token_id, 120, do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.15, generator=g)[0]
            text_s = args.smol_tok.decode(txt_s, skip_special_tokens=True)
            steps.append({"step": step + 1, "code": int(k), "text_sampled": text_s})
            hist.append({"role": "assistant", "text": text_s})
            if step < 3:
                if ai + 1 < len(turns) and turns[ai + 1]["role"] == "user":
                    hist.append(turns[ai + 1])
                else:
                    break
                ai += 2
        out.append({"conversation_id": ep.get("conversation_id"), "system_excerpt": (sys_text or "")[:250], "steps": steps})
    return out


def evaluate_split(split, records, cache, vq, policy, mouth, stage1, args, amp, device, offline_z=None, offline_texts=None):
    n = len(records)
    s1 = stage1_metrics(cache)
    s2 = stage2_metrics(vq, cache, device, split_seed=args.eval_seed)
    pred = s2.pop("_pred"); codes = s2.pop("_codes")
    ph = policy_health(policy, cache, codes, device, batch=512, seed=args.eval_seed + 3)
    nll = offline_z
    zsub = offline_z if offline_z is None else offline_z[split]
    raise RuntimeError("replaced in main")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=300)
    p.add_argument("--nll-batch", type=int, default=16)
    p.add_argument("--decode-batch", type=int, default=16)
    p.add_argument("--from-partial", action="store_true", help="reuse real_pretrained_eval_partial.json split metrics and only build qualitative outputs")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    run = Path(args.run); data = Path(args.data)
    # Latents + VQ/policy
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    s2cfg = json.loads((run / "stage2_metrics.json").read_text())["config"]
    pcfg = json.loads((run / "policy_metrics.json").read_text())["config"]
    vq = RealVQModel(cfg, num_codes=int(s2cfg["num_codes"]), max_history=int(s2cfg["history"]), predictor_dim=int(s2cfg["predictor_dim"])).to(device)
    load_ckpt(run / "vq.pt", vq, device)
    policy = RealPolicy(cfg, num_codes=int(pcfg["num_codes"]), max_history=int(pcfg["history"]), d_model=int(pcfg["policy_dim"]), n_layers=int(pcfg["policy_layers"])).to(device)
    load_ckpt(run / "policy.pt", policy, device)
    # Stage 1 ears
    from transformers import AutoTokenizer as BertTok
    stage1_tok, backbone = load_minilm(device)
    head = ProjectionHead(384, out_dim=args.state_dim).to(device)
    head.load_state_dict(torch.load(run / "projector.pt", map_location=device, weights_only=True)); head.eval()
    for m in (vq, policy, backbone, head):
        m.eval()
        for q in m.parameters(): q.requires_grad_(False)
    # Smol mouth
    smol_tok = BertTok.from_pretrained(LLM_NAME)
    if smol_tok.pad_token_id is None: smol_tok.pad_token = smol_tok.eos_token
    smcfg = json.loads((run / "smol_metrics.json").read_text())
    mouth = SmolMouth(state_dim=args.state_dim, n_prefix=int(smcfg["config"]["n_prefix"])).to(device)
    ck = torch.load(run / "smol_decoder.pt", map_location=device, weights_only=False)
    mouth.llm.load_state_dict(ck["llm"]); mouth.projector.load_state_dict(ck["projector"]); mouth.eval()
    mouth.to(dtype=torch.bfloat16)
    for q in mouth.parameters(): q.requires_grad_(False)
    args.smol_tok = smol_tok
    # Import helper from this module namespace for qualitative/rollouts (avoids top-level recursion)
    records = {"val": read_jsonl(data / "npc_val_views.jsonl"), "ood": read_jsonl(data / "limarp_ood_views.jsonl")}
    caches = {sp: torch.load(data / f"latents/{sp}.pt", map_location="cpu", weights_only=False) for sp in ("val", "ood")}
    report = {}
    partial_path = run / "real_pretrained_eval_partial.json"
    if args.from_partial and partial_path.exists():
        report = json.loads(partial_path.read_text())
        log(f"reusing partial split metrics from {partial_path}: keys={list(report)}")
    for sp in (() if report else ("val", "ood")):
        log(f"evaluating {sp} n={len(records[sp])}")
        recs, cache = records[sp], caches[sp]
        n = len(recs)
        s1 = stage1_metrics(cache)
        s2 = stage2_metrics(vq, cache, device, split_seed=args.eval_seed)
        pred = s2.pop("_pred"); codes = s2.pop("_codes")
        ph = policy_health(policy, cache, codes, device, batch=512, seed=args.eval_seed + 3)
        z_true = cache["target_mean"].float(); zero = torch.zeros_like(z_true)
        shuffled = z_true[_perm(n, args.eval_seed + 2)]
        modes = {"oracle": z_true, "predicted": pred, "shuffled_latent": shuffled, "zero_latent": zero}
        nll = {name: decoder_nll_smol(mouth, recs, smol_tok, z, device, batch_size=args.nll_batch) for name, z in modes.items()}
        # semantic sim on subset, greedy decode
        m = min(args.eval_samples, n)
        subset = _perm(n, args.eval_seed + 10).tolist()[:m]
        sim = {}
        samples = {}
        for name, z in modes.items():
            texts = _decodes_smol(mouth, z[subset], smol_tok, device, 96, False, batch=args.decode_batch)
            keys = [(recs[i]["system"], t) for i, t in zip(subset, texts)]
            emb = encode_stage1(stage1_tok, backbone, head, keys, device)
            # Split-mean centering BEFORE cosine normalization, fixed from the
            # target embeddings so every control is measured against the same origin.
            mu = cache["target_orig"].float().mean(dim=0, keepdim=True)
            tgt = cache["target_orig"][subset].float()
            cos = F.cosine_similarity(F.normalize(emb - mu, dim=-1), F.normalize(tgt - mu, dim=-1), dim=-1)
            sim[name] = {"mean_cosine": float(cos.mean()), "median_cosine": float(cos.median())}
            samples[name] = texts[:2]
        gates = {
            "stage1_rank_at_least_0.5": bool(s1["geometry"]["rank_fraction"] >= 0.5),
            "stage1_cross_view_retrieval_at_least_0.5": bool(s1["same_target_view_retrieval_top1"] >= 0.5),
            "stage2_active_at_least_half_codes": bool(s2["active_codes"] >= vq.num_codes // 2),
            "stage2_perplexity_at_least_half_codes": bool(s2["code_perplexity"] >= vq.num_codes / 2),
            "stage2_shuffled_history_error_at_least_2x": bool(s2["shuffled_over_normal_mse"] >= 2.0),
            "stage2_r2_vs_nochange_positive": bool(s2["r2_vs_nochange"] > 0.0),
            "stage3_predicted_nll_lower_than_shuffled": bool(nll["predicted"]["token_nll"] < nll["shuffled_latent"]["token_nll"]),
            "stage3_predicted_nll_lower_than_zero": bool(nll["predicted"]["token_nll"] < nll["zero_latent"]["token_nll"]),
            "stage3_oracle_nll_lower_than_predicted": bool(nll["oracle"]["token_nll"] < nll["predicted"]["token_nll"]),
            "stage3_predicted_semantic_above_shuffled_and_zero": bool(sim["predicted"]["mean_cosine"] > sim["shuffled_latent"]["mean_cosine"] and sim["predicted"]["mean_cosine"] > sim["zero_latent"]["mean_cosine"]),
            "stage3_shuffled_zero_semantic_drop_0.1": bool((sim["predicted"]["mean_cosine"] - max(sim["shuffled_latent"]["mean_cosine"], sim["zero_latent"]["mean_cosine"])) >= 0.1),
            "stage3_shuffled_zero_nll_gap_0.5": bool(min(nll["shuffled_latent"]["token_nll"], nll["zero_latent"]["token_nll"]) - nll["predicted"]["token_nll"] >= 0.5),
        }
        report[sp] = {"n": n, "stage1": s1, "stage2": s2, "policy": ph, "stage3": {"nll": nll, "semantic": sim}, "gates": gates, "all_pass": bool(all(gates.values()))}
        (run / "real_pretrained_eval_partial.json").write_text(json.dumps(report, indent=2))
        log(f"{sp} all_pass={report[sp]['all_pass']} gates={gates}")
    qual = qualitative(records["val"], caches["val"], vq, policy, mouth, device, args)
    rolls = rollouts(records["val"], stage1_tok, backbone, head, policy, vq, mouth, device, args)
    report["qualitative"] = {"val_examples": qual, "rollouts": rolls}
    (run / "real_pretrained_eval.json").write_text(json.dumps(report, indent=2))
    for sp in ("val", "ood"):
        s1, s2, s3, pp = report[sp]["stage1"], report[sp]["stage2"], report[sp]["stage3"], report[sp]["policy"]
        print(f"\n=== {sp} ===")
        print("stage1", {k: round(s1["geometry"][k],4) for k in ("rank_fraction","mean_offdiag_cosine","fraction_dead_dims_lt_0.05")}, "retrieval", round(s1["same_target_view_retrieval_top1"],4), "chance", round(s1["retrieval_chance"],5), "drift", s1["projector_drift"])
        print("stage2", {k: round(v,4) if isinstance(v,float) else v for k,v in s2.items() if k!="code_counts"})
        print("policy", {k: round(v,4) if isinstance(v,float) else v for k,v in pp.items()})
        print("nll", s3["nll"]); print("semantic", s3["semantic"])
    print("\nGATES")
    for sp in ("val","ood"):
        for k,v in report[sp]["gates"].items(): print(f"  {sp} {'PASS' if v else 'FAIL'} {k}")
    print("\nROLLOUTS")
    for i,r in enumerate(rolls,1):
        print(f"[rollout {i}] conv={r['conversation_id']} system={r['system_excerpt'][:120]}")
        for st in r["steps"]: print(f"  k={st['code']:02d} | {st['text_sampled'][:500]}")
    print("\nVAL EXAMPLES")
    for i,ex in enumerate(qual,1):
        print(f"[{i}] SYS: {ex['context']['system_excerpt'][:180]}")
        print("  CTX:", " || ".join(f"{h['role']}: {h['text'][:200]}" for h in ex["context"]["recent_history"]))
        print("  TARGET:", ex["target"][:500]); print("  ORACLE:", ex["oracle_decode"][:500]); print("  PRED:", ex["predicted_decode"][:500])


if __name__ == "__main__":
    main()
