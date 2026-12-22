"""Qualitative checks for the history-conditioned JEPA-planner mouth.

Outputs:
  1. The same 5 safe NPCv2 validation examples (oracle vs predicted latent).
  2. Three autonomous 4-turn re-encoded rollouts (temp=0.8, top-p=0.9, rep=1.15).
  3. Counterfactual move-steering test: 5 fixed validation contexts, exact same
     raw history, swap only the discrete VQ code k across 3 active codes and
     print the 3 responses side by side.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import textwrap
import time
from itertools import combinations
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .real_data import read_jsonl
from .real_eval import _perm, _safe_text
from .real_planner_common import (
    HIST_TOKENS,
    HIST_TURNS,
    TARGET_MAX_TOKENS,
    batch_histories,
    history_ids,
    history_mean_latents,
    stage3_input,
    stage3_input_dim,
    target_ids,
)
from .real_planner_eval import build_models, encode_stage1, resolve_checkpoint


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_generate(mouth, z: torch.Tensor, hist_ids: list[int], tok, device: torch.device,
                    max_new_tokens: int, seed: int, temperature: float = 0.8,
                    top_p: float = 0.9, repetition_penalty: float = 1.15) -> str:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    hi, hm = batch_histories([hist_ids], pad_id, device)
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    out = mouth.generate(
        z.float().to(device), hi, hm, tok.eos_token_id, max_new_tokens, do_sample=True,
        temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty, generator=None,
    )
    return tok.decode(out[0], skip_special_tokens=True)


@torch.no_grad()
def counterfactual_for_context(models, cache: dict[str, torch.Tensor], rec: dict[str, Any], i: int,
                               codes: list[int], args, device: torch.device, seed: int) -> dict[str, Any]:
    vq, mouth, tok = models["vq"], models["mouth"], models["smol_tok"]
    hids = history_ids(rec, tok, args.hist_tokens, args.hist_turns)
    st = cache["hist_latents"][i : i + 1].float().to(device)
    ro = cache["hist_roles"][i : i + 1].long().to(device)
    va = cache["hist_valid"][i : i + 1].bool().to(device)
    hm = None if args.latent_centering == "raw" else history_mean_latents(st, va)
    outputs = []
    zhats = []
    for code in codes:
        code_t = torch.tensor([int(code)], dtype=torch.long, device=device)
        zhat = vq.predictor(st, ro, va, vq.codebook[code_t]).float()
        zhat = stage3_input(zhat, hm, args.latent_centering)
        # Same seed for every code -> paired sampling stream, only k differs.
        text = sample_generate(mouth, zhat, hids, tok, device, args.max_new, seed,
                               temperature=args.temperature, top_p=args.top_p,
                               repetition_penalty=args.repetition_penalty)
        zhats.append(zhat.squeeze(0).cpu())
        outputs.append({"code": int(code), "text": text})
    zstack = torch.stack(zhats)
    cos = F.cosine_similarity(zstack[:, None, :], zstack[None, :, :], dim=-1)
    pair_cos = [float(cos[a, b]) for a, b in combinations(range(len(codes)), 2)]
    # Lexical overlap across counterfactual outputs (characteristic of steering strength).
    toks = [set(re.findall(r"[a-z0-9']+", o["text"].lower())) for o in outputs]
    jac = []
    for a, b in combinations(range(len(toks)), 2):
        union = len(toks[a] | toks[b])
        jac.append(len(toks[a] & toks[b]) / union if union else 1.0)
    return {
        "index": i,
        "system_excerpt": (rec.get("system") or "")[:300],
        "recent_history": [{"role": h["role"], "text": h["text"][:400]} for h in rec["history"][-4:]],
        "target": rec["target"],
        "outputs": outputs,
        "zhat_pairwise_cosine": pair_cos,
        "output_pairwise_jaccard": jac,
    }


def side_by_side(titles: list[str], texts: list[str], width: int = 54, max_chars: int = 480) -> None:
    cols = []
    for title, text in zip(titles, texts):
        t = re.sub(r"\s+", " ", text or "").strip()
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
def build_rollouts(models, cache, records, device: torch.device, args) -> list[dict[str, Any]]:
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
                ok = False
                break
            c += 1
            j += 2
        if not ok or c < 4:
            continue
        if not _safe_text(" ".join(t["text"] for t in turns[max(0, start - 2) : min(len(turns), start + 8)])):
            continue
        cands.append((ep, start))
    if not cands:
        return []
    rng = random.Random(77)
    rng.shuffle(cands)
    g_pol = torch.Generator(device=device).manual_seed(4321)
    g_txt = torch.Generator(device=device).manual_seed(2029)
    vq, policy, mouth = models["vq"], models["policy"], models["mouth"]
    tok, stage1_tok, backbone, head = models["smol_tok"], models["stage1_tok"], models["backbone"], models["head"]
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
            k = int(torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=g_pol).item())
            zhat_raw = vq.predictor(st, ro, va, vq.codebook[torch.tensor([k], device=device)]).float()
            hm = None if args.latent_centering == "raw" else history_mean_latents(st, va)
            zhat = stage3_input(zhat_raw, hm, args.latent_centering)
            # Raw recent history visible to SmolLM2 (last hist_turns turns).
            raw_rec = {"system": sys_text, "history": hist[-args.hist_turns:]}
            hids = history_ids(raw_rec, tok, args.hist_tokens, args.hist_turns)
            seed = int(torch.randint(0, 2**31 - 1, (1,), generator=g_txt, device=device).item())
            text = sample_generate(mouth, zhat, hids, tok, device, args.max_new, seed,
                                   temperature=args.temperature, top_p=args.top_p,
                                   repetition_penalty=args.repetition_penalty)
            steps.append({"step": step + 1, "code": k, "text_sampled": text})
            hist.append({"role": "assistant", "text": text})
            if step < 3:
                if ai + 1 < len(turns) and turns[ai + 1]["role"] == "user":
                    hist.append(turns[ai + 1])
                else:
                    break
                ai += 2
        out.append({
            "conversation_id": ep.get("conversation_id"),
            "system_excerpt": (sys_text or "")[:250],
            "steps": steps,
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, default=Path("runs/real_pt_planner"))
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--history", type=int, default=8, help="Stage 2 latent history length for rollouts")
    p.add_argument("--hist-turns", type=int, default=HIST_TURNS)
    p.add_argument("--hist-tokens", type=int, default=HIST_TOKENS)
    p.add_argument("--target-max", type=int, default=TARGET_MAX_TOKENS)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=300, help="search window for safe val examples")
    p.add_argument("--latent-centering", choices=("raw", "history-mean", "dual"), default="raw")
    p.add_argument("--max-new", type=int, default=120)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--codes", type=str, default="", help="comma-separated 3 VQ codes; default select 3 active codes")
    p.add_argument("--output", type=str, default="")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run, data = Path(args.run), Path(args.data)
    ckpt = resolve_checkpoint(run, args.checkpoint or None)
    planner_dim = stage3_input_dim(args.state_dim, args.latent_centering)
    log(f"loading planner checkpoint {ckpt} (latent_centering={args.latent_centering}, input_dim={planner_dim})")
    models = build_models(run, ckpt, device, args.state_dim, planner_input_dim=planner_dim)
    vq, mouth, tok = models["vq"], models["mouth"], models["smol_tok"]
    recs = read_jsonl(data / "npc_val_views.jsonl")
    cache = torch.load(data / "latents/val.pt", map_location="cpu", weights_only=False)

    # Determine active val codes (IDM-inferred from true targets, frozen Stage 2).
    with torch.no_grad():
        k_val = []
        for s in range(0, len(recs), 512):
            sl = slice(s, min(s + 512, len(recs)))
            zp = cache["z_prev"][sl].float().to(device)
            zn = cache["target_mean"][sl].float().to(device)
            h = vq.idm(zp, zn)
            k_val.append(torch.cdist(h, vq.codebook, p=2).square().argmin(dim=-1).cpu())
        k_val = torch.cat(k_val)
    counts = torch.bincount(k_val, minlength=vq.num_codes)
    active = [int(c) for c in torch.nonzero(counts > 0).flatten().tolist()]
    if args.codes:
        chosen_codes = [int(x) for x in args.codes.split(",")]
    else:
        # Pick 3 active codes among the 16 most frequent that are maximally
        # separated in codebook space, so the move-swap test is informative.
        top = sorted(active, key=lambda c: (-int(counts[c]), c))[:16]
        cb = vq.codebook.detach().float().cpu()
        best_triple, best_score = None, -1.0
        for tri in combinations(top, 3):
            score = 0.0
            for a, b in combinations(tri, 2):
                score += float(torch.norm(cb[a] - cb[b]))
            if score > best_score:
                best_triple, best_score = tri, score
        chosen_codes = list(best_triple) if best_triple else active[:3]
    log(f"val active codes={len(active)}/{vq.num_codes}; selected counterfactual codes={chosen_codes} "
        f"counts={[int(counts[c]) for c in chosen_codes]}")

    # Same deterministic first 5 safe val examples as prior evaluations.
    idxs: list[int] = []
    for i in range(min(args.eval_samples, len(recs))):
        if _safe_text(recs[i]["target"]) and _safe_text(recs[i]["system"]):
            idxs.append(i)
        if len(idxs) >= 5:
            break
    if not idxs:
        idxs = list(range(min(5, len(recs))))
    log(f"fixed validation contexts (first 5 safe): {idxs}")

    # 1) Oracle vs predicted latent on the same 5 val examples (paired seeds).
    examples = []
    for j, i in enumerate(idxs):
        rec = recs[i]
        hids = history_ids(rec, tok, args.hist_tokens, args.hist_turns)
        hm = None if args.latent_centering == "raw" else history_mean_latents(
            cache["hist_latents"][i : i + 1], cache["hist_valid"][i : i + 1]
        )
        z_oracle_raw = cache["target_mean"][i : i + 1].float()
        z_oracle = stage3_input(z_oracle_raw, hm, args.latent_centering)
        zp = cache["z_prev"][i : i + 1].float().to(device)
        zn = cache["target_mean"][i : i + 1].float().to(device)
        k_true = int(vq.infer_codes(zp, zn).item())
        st = cache["hist_latents"][i : i + 1].float().to(device)
        ro = cache["hist_roles"][i : i + 1].long().to(device)
        va = cache["hist_valid"][i : i + 1].bool().to(device)
        z_pred_raw = vq.predictor(st, ro, va, vq.codebook[torch.tensor([k_true], device=device)]).float().cpu()
        z_pred = stage3_input(z_pred_raw, hm, args.latent_centering)
        seed = args.eval_seed + 1000 + 37 * j
        t_or = sample_generate(mouth, z_oracle, hids, tok, device, args.max_new, seed,
                               temperature=args.temperature, top_p=args.top_p,
                               repetition_penalty=args.repetition_penalty)
        t_pr = sample_generate(mouth, z_pred, hids, tok, device, args.max_new, seed,
                               temperature=args.temperature, top_p=args.top_p,
                               repetition_penalty=args.repetition_penalty)
        ex = {
            "index": i,
            "context": {
                "system_excerpt": (rec.get("system") or "")[:300],
                "recent_history": [{"role": h["role"], "text": h["text"][:400]} for h in rec["history"][-4:]],
            },
            "target": rec["target"],
            "true_code": k_true,
            "oracle_decode": t_or,
            "predicted_decode": t_pr,
            "seed": seed,
        }
        examples.append(ex)
        print(f"\n[val example {j+1}] idx={i} true_code={k_true} seed={seed}", flush=True)
        print("  SYS:", (rec.get("system") or "")[:200].replace("\n", " "))
        for h in rec["history"][-4:]:
            print(f"  {h['role']}: {h['text'][:300].replace(chr(10), ' ')}")
        print("  TARGET:", rec["target"][:500].replace("\n", " "))
        print("  ORACLE:", t_or[:700].replace("\n", " "))
        print("  PRED  :", t_pr[:700].replace("\n", " "), flush=True)

    # 2) Three autonomous 4-turn re-encoded rollouts.
    log("building 3 autonomous 4-turn re-encoded rollouts")
    rolls = build_rollouts(models, cache, recs, device, args)
    for ri, ro in enumerate(rolls, 1):
        print(f"\n[rollout {ri}] conv={ro['conversation_id']} system={ro['system_excerpt'][:120]}")
        for st in ro["steps"]:
            print(f"  step {st['step']} k={st['code']:02d} | {st['text_sampled'][:500].replace(chr(10), ' ')}")

    # 3) Counterfactual move-steering test.
    log("running counterfactual VQ-code move-steering test")
    cf_contexts = []
    for j, i in enumerate(idxs):
        seed = args.eval_seed + 5000 + 41 * j
        ctx = counterfactual_for_context(models, cache, recs[i], i, chosen_codes, args, device, seed)
        # Attach the true IDM code for reference.
        zp = cache["z_prev"][i : i + 1].float().to(device)
        zn = cache["target_mean"][i : i + 1].float().to(device)
        ctx["true_code"] = int(vq.infer_codes(zp, zn).item())
        ctx["seed"] = seed
        cf_contexts.append(ctx)
        print(f"\n=== COUNTERFACTUAL context {j+1} (val idx {i}, true_code={ctx['true_code']}) ===")
        print("SYS:", (recs[i].get("system") or "")[:200].replace("\n", " "))
        print("RECENT HISTORY:")
        for h in recs[i]["history"][-4:]:
            print(f"  {h['role']}: {h['text'][:260].replace(chr(10), ' ')}")
        print("TARGET:", recs[i]["target"][:300].replace("\n", " "))
        titles = [f"VQ code k={o['code']} (count={int(counts[o['code']])})" for o in ctx["outputs"]]
        side_by_side(titles, [o["text"] for o in ctx["outputs"]], width=54, max_chars=520)
        print("zhat pairwise cosine:", [round(x, 4) for x in ctx["zhat_pairwise_cosine"]],
              "output pairwise jaccard:", [round(x, 4) for x in ctx["output_pairwise_jaccard"]], flush=True)

    out_path = Path(args.output) if args.output else run / "planner_qualitative.json"
    payload = {
        "meta": {
            "checkpoint": str(ckpt),
            "checkpoint_config": models["checkpoint_cfg"],
            "eval_seed": args.eval_seed,
            "hist_turns": args.hist_turns,
            "hist_tokens": args.hist_tokens,
            "target_max": args.target_max,
            "latent_centering": args.latent_centering,
            "planner_input_dim": planner_dim,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "max_new": args.max_new,
            "fixed_val_indices": idxs,
            "active_val_codes": active,
            "counterfactual_codes": chosen_codes,
            "code_counts_val": [int(x) for x in counts.tolist()],
        },
        "val_examples": examples,
        "rollouts": rolls,
        "counterfactual": {
            "codes": chosen_codes,
            "num_active_val_codes": len(active),
            "contexts": cf_contexts,
            "mean_zhat_pairwise_cosine": float(sum(sum(c["zhat_pairwise_cosine"]) for c in cf_contexts) / max(1, 3 * len(cf_contexts))),
            "mean_output_pairwise_jaccard": float(sum(sum(c["output_pairwise_jaccard"]) for c in cf_contexts) / max(1, 3 * len(cf_contexts))),
        },
    }
    out_path.write_text(json.dumps(payload, indent=2))
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
