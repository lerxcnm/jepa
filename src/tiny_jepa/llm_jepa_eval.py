"""Apples-to-apples evaluation of Plain SmolLM2 (A) vs LLM-JEPA SmolLM2 (B)."""

from __future__ import annotations

import argparse
import json
import math
import random
import textwrap
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .llm_jepa_common import (
    HIST_TOKENS,
    HIST_TURNS,
    batch_histories,
    build_tokenizer,
    eval_target_nll,
    history_ids,
    load_jepa_model,
    mean_pool_hidden,
    target_ids,
    target_view_ids,
)
from .real_data import read_jsonl
from .real_eval import _perm, _safe_text

BACKBONE = "sentence-transformers/all-MiniLM-L6-v2"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def side_by_side(titles: list[str], texts: list[str], width: int = 42, max_chars: int = 300) -> None:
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
def encode_minilm(texts: list[str], mtok, mbackbone, device: torch.device, batch_size: int = 128) -> torch.Tensor:
    outs = []
    for s in range(0, len(texts), batch_size):
        batch = texts[s : s + batch_size]
        enc = mtok(batch, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        hs = mbackbone(**enc).last_hidden_state.float()
        m = enc["attention_mask"].float().unsqueeze(-1)
        pooled = (hs * m).sum(1) / m.sum(1).clamp_min(1.0)
        outs.append(F.normalize(pooled, dim=-1).cpu())
    return torch.cat(outs)


@torch.no_grad()
def generate_texts(model, hist_lists: list[list[int]], indices: list[int], tok, device: torch.device,
                   max_new_tokens: int = 96, do_sample: bool = False, temperature: float = 0.8,
                   top_p: float = 0.9, repetition_penalty: float = 1.15,
                   batch_size: int = 16, seed: int | None = None) -> list[str]:
    was = model.training
    model.eval()
    out: list[str] = []
    for s in range(0, len(indices), batch_size):
        idx = indices[s : s + batch_size]
        hi, hm = batch_histories(hist_lists, tok.pad_token_id, device, indices=idx)
        if do_sample and seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        gen = model.generate(
            input_ids=hi, attention_mask=hm, max_new_tokens=max_new_tokens,
            do_sample=do_sample, temperature=temperature, top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
        prompt_len = hi.shape[1]
        out.extend(tok.batch_decode(gen[:, prompt_len:], skip_special_tokens=True))
    if was:
        model.train()
    return out


@torch.no_grad()
def view_embeddings(model, view_token_lists: list[list[int]], pad_id: int, device: torch.device,
                    batch_size: int = 64) -> torch.Tensor:
    model.eval()
    n = len(view_token_lists)
    emb = []
    for s in range(0, n, batch_size):
        chunk = view_token_lists[s : s + batch_size]
        lt = max(len(x) for x in chunk)
        ids = torch.full((len(chunk), lt), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), lt), dtype=torch.long)
        for i, x in enumerate(chunk):
            ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            mask[i, : len(x)] = 1
        emb.append(mean_pool_hidden(model, ids.to(device), mask.to(device)).cpu())
    return torch.cat(emb)


def cross_view_retrieval(emb: torch.Tensor, n: int, num_views: int = 3) -> dict[str, float]:
    z = F.normalize(emb.float(), dim=-1)
    total = z.shape[0]
    correct = 0
    same_cos_sum = 0.0
    same_cos_n = 0
    diff_cos_sum = 0.0
    diff_cos_n = 0
    chunk = 512
    for s in range(0, total, chunk):
        e = min(total, s + chunk)
        sim = z[s:e] @ z.t()
        rows = torch.arange(e - s)
        sim[rows, s + rows] = -2.0
        nn = sim.argmax(dim=-1)
        correct += int((nn // num_views == torch.arange(s, e) // num_views).sum().item())
        # cosine statistics for this chunk
        same_mask = (torch.arange(s, e)[:, None] // num_views) == (torch.arange(total)[None, :] // num_views)
        diag = (torch.arange(s, e)[:, None]) == torch.arange(total)[None, :]
        same_vals = sim[same_mask & ~diag]
        diff_vals = sim[~same_mask]
        same_cos_sum += float(same_vals.sum().item())
        same_cos_n += int(same_vals.numel())
        diff_cos_sum += float(diff_vals.sum().item())
        diff_cos_n += int(diff_vals.numel())
    chance = (num_views - 1) / max(1, total - 1)
    return {
        "n_targets": n, "num_views": num_views,
        "top1_same_target_cross_view": correct / max(1, total),
        "chance": chance,
        "same_target_cos_mean": same_cos_sum / max(1, same_cos_n),
        "different_target_cos_mean": diff_cos_sum / max(1, diff_cos_n),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, default=Path("runs/llm_jepa"))
    p.add_argument("--out", type=Path, default=Path("runs/llm_jepa/eval.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=300)
    p.add_argument("--nll-batch", type=int, default=8)
    p.add_argument("--decode-batch", type=int, default=16)
    p.add_argument("--semantic-max-new", type=int, default=96)
    p.add_argument("--example-max-new", type=int, default=120)
    p.add_argument("--rollout-turns", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="Debug only: first N records per split")
    p.add_argument("--skip-rollouts", action="store_true")
    p.add_argument("--skip-retrieval", action="store_true")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(args.run)
    data_dir = Path(args.data_dir)
    tok_plain, model_plain, _, _, ck_plain = load_jepa_model(run / "plain/final.pt", device, merge_for_inference=True)
    tok_jepa, model_jepa, pred_ids_jepa, pred_emb_jepa, ck_jepa = load_jepa_model(
        run / "jepa/final.pt", device, merge_for_inference=True,
    )
    model_plain.config.use_cache = True
    model_jepa.config.use_cache = True
    # Ensure prompt tokenization is identical for ordinary text across models.
    tok_eval, _ = build_tokenizer(False)
    log(f"loaded plain (ckpt {ck_plain.get('config')}) and jepa (ckpt {ck_jepa.get('config')})")
    mtok = AutoTokenizer.from_pretrained(BACKBONE)
    mbackbone = AutoModel.from_pretrained(BACKBONE).to(device).eval()
    for q in mbackbone.parameters():
        q.requires_grad_(False)
    pad_id = int(tok_eval.pad_token_id)
    records = {"val": read_jsonl(data_dir / "npc_val_views.jsonl"),
               "ood": read_jsonl(data_dir / "limarp_ood_views.jsonl")}
    if args.limit:
        records = {sp: rows[: args.limit] for sp, rows in records.items()}
    hist = {sp: [history_ids(r, tok_eval, HIST_TOKENS, HIST_TURNS) for r in rows]
            for sp, rows in records.items()}
    tgt = {sp: [target_ids(r["target"], tok_eval) for r in rows]
           for sp, rows in records.items()}
    report: dict[str, Any] = {
        "meta": {
            "eval_seed": args.eval_seed, "eval_samples": args.eval_samples,
            "hist_tokens": HIST_TOKENS, "hist_turns": HIST_TURNS,
            "plain_config": ck_plain.get("config"), "jepa_config": ck_jepa.get("config"),
            "jepa_train_metrics": json.loads((run / "jepa/train_metrics.json").read_text()),
            "plain_train_metrics": json.loads((run / "plain/train_metrics.json").read_text()),
            "decoding": {"sample_temperature": 0.8, "top_p": 0.9, "repetition_penalty": 1.15,
                         "max_new_tokens": args.semantic_max_new, "semantic_generation": "greedy, max 96"},
        },
        "splits": {},
    }
    for sp in ("val", "ood"):
        recs = records[sp]
        n = len(recs)
        log(f"evaluating {sp} n={n}")
        nll_plain = eval_target_nll(model_plain, hist[sp], tgt[sp], pad_id, device, batch_size=args.nll_batch)
        nll_jepa = eval_target_nll(model_jepa, hist[sp], tgt[sp], pad_id, device, batch_size=args.nll_batch)
        log(f"  NLL plain={nll_plain['token_nll']:.4f} ppl={nll_plain['perplexity']:.2f} | "
            f"jepa={nll_jepa['token_nll']:.4f} ppl={nll_jepa['perplexity']:.2f}")
        m = min(args.eval_samples, n)
        subset = _perm(n, args.eval_seed + 10).tolist()[:m]
        targets = [recs[i]["target"] for i in subset]
        target_emb = encode_minilm(targets, mtok, mbackbone, device)
        sem = {}
        for name, model, tok in (("plain", model_plain, tok_eval), ("jepa", model_jepa, tok_eval)):
            t0 = time.time()
            texts = generate_texts(model, hist[sp], subset, tok, device, max_new_tokens=args.semantic_max_new,
                                   do_sample=False, batch_size=args.decode_batch)
            emb = encode_minilm(texts, mtok, mbackbone, device)
            cos = F.cosine_similarity(emb, target_emb, dim=-1)
            sem[name] = {"mean_cosine": float(cos.mean()), "median_cosine": float(cos.median()),
                         "preview": texts[:2]}
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"  semantic {name}: mean={float(cos.mean()):.4f} median={float(cos.median()):.4f} ({time.time()-t0:.0f}s)")
        retr = {}
        if not args.skip_retrieval:
            # Cross-view retrieval on cached original + DE-back + FR-back target views.
            view_lists = []
            for r in recs:
                vv = r.get("views") or [r["target"]]
                for vi in range(3):
                    view_lists.append(target_view_ids(r, tok_eval, vi if vi < len(vv) else 0))
            for name, model in (("plain", model_plain), ("jepa", model_jepa)):
                t0 = time.time()
                emb = view_embeddings(model, view_lists, pad_id, device, batch_size=64)
                retr[name] = cross_view_retrieval(emb, n, num_views=3)
                log(f"  retrieval {name}: top1={retr[name]['top1_same_target_cross_view']:.4f} "
                    f"chance={retr[name]['chance']:.5f} same_cos={retr[name]['same_target_cos_mean']:.4f} "
                    f"({time.time()-t0:.0f}s)")
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        report["splits"][sp] = {
            "n": n, "nll": {"plain": nll_plain, "jepa": nll_jepa},
            "semantic": sem, "retrieval": retr,
            "delta_jepa_minus_plain": {
                "nll": nll_jepa["token_nll"] - nll_plain["token_nll"],
                "semantic_cosine": sem["jepa"]["mean_cosine"] - sem["plain"]["mean_cosine"],
                **({"retrieval_top1": retr["jepa"]["top1_same_target_cross_view"] - retr["plain"]["top1_same_target_cross_view"]}
                   if retr else {}),
            },
        }
    # 5 side-by-side safe val examples (same deterministic selection style).
    idxs = []
    for i, r in enumerate(records["val"]):
        if _safe_text(r["target"]) and _safe_text(r.get("system") or ""):
            idxs.append(i)
        if len(idxs) >= 5:
            break
    examples = []
    print("\n=== 5 SIDE-BY-SIDE VAL EXAMPLES: Context -> Target -> Plain -> LLM-JEPA ===")
    for j, i in enumerate(idxs):
        r = records["val"][i]
        seed = args.eval_seed + 7000 + 37 * j
        t_plain = generate_texts(model_plain, hist["val"], [i], tok_eval, device,
                                 max_new_tokens=args.example_max_new, do_sample=True,
                                 batch_size=1, seed=seed)[0]
        t_jepa = generate_texts(model_jepa, hist["val"], [i], tok_eval, device,
                                max_new_tokens=args.example_max_new, do_sample=True,
                                batch_size=1, seed=seed)[0]
        ctx = " || ".join(f"{h['role']}: {h['text']}" for h in r["history"][-4:])
        if r.get("system"):
            ctx = "SYS: " + r["system"][:180] + " || " + ctx
        ex = {"index": i, "conversation_id": r.get("conversation_id"), "context": ctx,
              "target": r["target"], "plain": t_plain, "jepa": t_jepa, "seed": seed}
        examples.append(ex)
        print(f"\n[example {j+1}] idx={i} conv={r.get('conversation_id')}")
        side_by_side(["CONTEXT", "TARGET", "PLAIN SmolLM2", "LLM-JEPA SmolLM2"],
                     [ctx, r["target"], t_plain, t_jepa])
    report["examples_val"] = examples
    # 3 autonomous 4-turn rollouts for both models (same held-out user turns and paired seeds).
    if not args.skip_rollouts:
        episodes = read_jsonl(data_dir / "episodes_val.jsonl")
        cands = []
        for ep in episodes:
            turns = ep["turns"]
            ai = [i for i, t in enumerate(turns) if t["role"] == "assistant" and i > 0 and turns[i - 1]["role"] == "user"]
            if len(ai) < args.rollout_turns:
                continue
            start = ai[0]
            ok = True
            c = 0
            j = start
            while j < len(turns) and c < args.rollout_turns:
                if turns[j]["role"] != "assistant" or (j > 0 and turns[j - 1]["role"] != "user"):
                    ok = False
                    break
                c += 1
                j += 2
            if not ok or c < args.rollout_turns:
                continue
            if not _safe_text(" ".join(t["text"] for t in turns[max(0, start - 2) : min(len(turns), start + 2 * args.rollout_turns)])):
                continue
            cands.append((ep, start))
        rng = random.Random(77)
        rng.shuffle(cands)
        rollouts = []
        print("\n=== 3 AUTONOMOUS 4-TURN ROLLOUTS (Plain vs LLM-JEPA) ===")
        for ri, (ep, start) in enumerate(cands[:3]):
            turns = ep["turns"]
            sys_text = ep.get("system") or ""
            hist_plain = [dict(t) for t in turns[:start]]
            hist_jepa = [dict(t) for t in turns[:start]]
            ai = start
            steps = []
            for step in range(args.rollout_turns):
                seed = args.eval_seed + 9000 + ri * 100 + step
                rec_p = {"system": sys_text, "history": hist_plain[-HIST_TURNS:]}
                rec_j = {"system": sys_text, "history": hist_jepa[-HIST_TURNS:]}
                hp = history_ids(rec_p, tok_eval, HIST_TOKENS, HIST_TURNS)
                hj = history_ids(rec_j, tok_eval, HIST_TOKENS, HIST_TURNS)
                tp = generate_texts(model_plain, [hp], [0], tok_eval, device,
                                    max_new_tokens=args.example_max_new, do_sample=True,
                                    batch_size=1, seed=seed)[0]
                tj = generate_texts(model_jepa, [hj], [0], tok_eval, device,
                                    max_new_tokens=args.example_max_new, do_sample=True,
                                    batch_size=1, seed=seed)[0]
                steps.append({"turn": step + 1, "plain": tp, "jepa": tj})
                hist_plain.append({"role": "assistant", "text": tp})
                hist_jepa.append({"role": "assistant", "text": tj})
                if step < args.rollout_turns - 1:
                    if ai + 1 < len(turns) and turns[ai + 1]["role"] == "user":
                        hist_plain.append(dict(turns[ai + 1]))
                        hist_jepa.append(dict(turns[ai + 1]))
                    else:
                        break
                    ai += 2
            ro = {"conversation_id": ep.get("conversation_id"), "start_turn": start,
                  "initial_history": [t["text"] for t in turns[max(0, start - 3) : start]],
                  "steps": steps}
            rollouts.append(ro)
            print(f"\n[rollout {ri+1}] conv={ro['conversation_id']} start={start}")
            for st in steps:
                print(f"  turn {st['turn']}")
                print(f"    PLAIN: {st['plain'][:350].replace(chr(10), ' ')}")
                print(f"    JEPA : {st['jepa'][:350].replace(chr(10), ' ')}")
        report["rollouts"] = rollouts
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    log(f"wrote {args.out}")
    for sp in ("val", "ood"):
        s = report["splits"][sp]
        print(f"\n[{sp}] NLL plain={s['nll']['plain']['token_nll']:.4f} jepa={s['nll']['jepa']['token_nll']:.4f}; "
              f"ppl plain={s['nll']['plain']['perplexity']:.2f} jepa={s['nll']['jepa']['perplexity']:.2f}; "
              f"sem plain={s['semantic']['plain']['mean_cosine']:.4f} jepa={s['semantic']['jepa']['mean_cosine']:.4f}"
              + (f"; retr plain={s['retrieval']['plain']['top1_same_target_cross_view']:.4f} "
                 f"jepa={s['retrieval']['jepa']['top1_same_target_cross_view']:.4f}" if s["retrieval"] else ""))


if __name__ == "__main__":
    main()
