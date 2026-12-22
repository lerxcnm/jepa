"""Gate 1: evaluate oracle reconstructions of the frozen Stage 1 sentence AE."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer

from .lcm_ae import load_ae, load_t5_tokenizer
from .lcm_metrics import noun_preservation, summarize_reconstruction
from .real_data import read_jsonl
from .real_eval import _safe_text


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


KW_FORMS = {
    "nerd": ("nerd", "nerds", "nerdy"),
    "glasses": ("glasses", "glass", "eyeglasses", "spectacles"),
    "bully": ("bully", "bullies", "bullied", "bullying"),
}


def keyword_present(text: str, group: str) -> bool:
    low = " " + text.lower() + " "
    return any((" " + f in low) or (f + " " in low) for f in KW_FORMS[group])


def probe_sentences(data_dir: Path, split: str) -> list[str]:
    path = data_dir / ("episodes_val.jsonl" if split == "val" else "episodes_ood.jsonl")
    if not path.exists():
        return []
    seen = set()
    out = []
    for ep in read_jsonl(path):
        for b in ep.get("beats") or []:
            if b.get("role") != "assistant":
                continue
            t = b["text"]
            if t in seen:
                continue
            if any(keyword_present(t, g) for g in KW_FORMS):
                seen.add(t)
                out.append(t)
    return out


def pick_pairs(origs, recons, n, predicates=None):
    out = []
    used = set()
    if predicates:
        for pred in predicates:
            for i, (o, r) in enumerate(zip(origs, recons)):
                if i in used or not _safe_text(o) or not _safe_text(r):
                    continue
                if pred(o):
                    out.append({"index": i, "original": o, "reconstructed": r})
                    used.add(i)
                    break
    for i, (o, r) in enumerate(zip(origs, recons)):
        if len(out) >= n:
            break
        if i in used or not _safe_text(o) or not _safe_text(r):
            continue
        out.append({"index": i, "original": o, "reconstructed": r})
        used.add(i)
    return out[:n]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--ae", type=Path, default=Path("runs/lcm_sentence_ae/ae_best.pt"))
    p.add_argument("--out", type=Path, default=Path("runs/lcm_sentence_ae/gate1_eval.json"))
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-beams", type=int, default=4)
    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--no-repeat-ngram-size", type=int, default=0)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--limit", type=int, default=0, help="Debug only: evaluate first N per split")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    t5tok = load_t5_tokenizer()
    ae, ck = load_ae(args.ae, device)
    log(f"loaded AE {args.ae}: latent_dim={ae.latent_dim} config={ck.get('config')}")
    # Frozen MiniLM embeddings for semantic cosine (mean-pooled).
    mtok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
    mbackbone = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(device).eval()
    for q in mbackbone.parameters():
        q.requires_grad_(False)

    report = {"ae": str(args.ae), "ae_config": ck.get("config"), "splits": {}}
    all_orig, all_recon = {}, {}
    for sp, fname in (("val", "records_val.jsonl"), ("ood", "records_ood.jsonl")):
        rows = read_jsonl(Path(args.data_dir) / fname)
        if args.limit:
            rows = rows[: args.limit]
        origs = [r["target"] for r in rows]
        t0 = time.time()
        recons = ae.reconstruct_texts(
            t5tok, origs, device=device, max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams, batch_size=args.batch_size,
            no_repeat_ngram_size=args.no_repeat_ngram_size,
            repetition_penalty=args.repetition_penalty,
        )
        all_orig[sp], all_recon[sp] = origs, recons
        metrics = summarize_reconstruction(recons, origs, mtok, mbackbone, device)
        log(f"{sp} n={len(origs)} recon in {time.time()-t0:.0f}s: "
            f"bleu={metrics['bleu']:.4f} rougeL={metrics['rouge_l_f1']:.4f} "
            f"sem_cos={metrics['semantic_cosine_mean']:.4f} exact={metrics['exact_match']:.4f}")
        report["splits"][sp] = {"n": len(origs), "metrics": metrics}

    # Separate held-out noun-probe set drawn from all assistant beats containing
    # the target noun families in the saved val/OOD episodes.
    all_probe = {}
    for sp in ("val", "ood"):
        probes = probe_sentences(Path(args.data_dir), sp)
        if args.limit:
            probes = probes[: args.limit]
        if probes:
            prec = ae.reconstruct_texts(
                t5tok, probes, device=device, max_new_tokens=args.max_new_tokens,
                num_beams=args.num_beams, batch_size=args.batch_size,
                no_repeat_ngram_size=args.no_repeat_ngram_size,
                repetition_penalty=args.repetition_penalty,
            )
            pm = noun_preservation(prec, probes)
            report["splits"][sp]["probe_noun_metrics"] = pm
            log(f"{sp} noun-probe n={len(probes)}: " + json.dumps({
                k: v for k, v in pm.items() if "keyword" in k or k == "proper_noun_recall"
            }))
            all_probe[sp] = (probes, prec)
        else:
            all_probe[sp] = ([], [])

    # Print 5 diverse val pairs (nerd/glasses/bully/name/general) and 5 OOD pairs.
    val_sets = [(all_orig["val"], all_recon["val"])]
    if all_probe["val"][0]:
        val_sets.append(all_probe["val"])
    vo = sum((list(x) for x, _ in val_sets), [])
    vr = sum((list(y) for _, y in val_sets), [])
    val_pairs = pick_pairs(vo, vr, 5, predicates=[
        lambda s: keyword_present(s, "nerd"), lambda s: keyword_present(s, "glasses"),
        lambda s: keyword_present(s, "bully"),
        lambda s: any(w[0].isupper() for w in s.split()[1:]),
    ])
    oo = list(all_orig["ood"]) + list(all_probe["ood"][0])
    orr = list(all_recon["ood"]) + list(all_probe["ood"][1])
    ood_pairs = pick_pairs(oo, orr, 5, predicates=[
        lambda s: keyword_present(s, "glasses"),
        lambda s: any(w[0].isupper() for w in s.split()[1:]),
    ])
    pairs = [{"split": "val", **x} for x in val_pairs] + [{"split": "ood", **x} for x in ood_pairs]
    report["pairs_10"] = pairs
    print("\n=== HARD GATE 1: 10 ORACLE RECONSTRUCTION PAIRS ===")
    for i, x in enumerate(pairs, 1):
        print(f"[{i:02d}] ({x['split']}) ORIG: {x['original']}")
        print(f"     -> RECON: {x['reconstructed']}")
    print("\n=== GATE 1 METRICS ===")
    for sp in ("val", "ood"):
        print(sp, json.dumps(report["splits"][sp]["metrics"], indent=2))
    # Gate criteria: noun/keyword + proper noun retention must be reliable.
    val_m = report["splits"]["val"]["metrics"]
    ood_m = report["splits"]["ood"]["metrics"]
    kw_checks = {}
    for tag in ("val", "ood"):
        pm = report["splits"][tag].get("probe_noun_metrics", {})
        for k in ("nerd", "glasses", "bully"):
            cnt = int(pm.get(f"keyword_{k}_count", 0))
            rec = float(pm.get(f"keyword_{k}_recall", 0.0))
            kw_checks[f"{tag}_{k}"] = {"count": cnt, "recall": rec}
    proper_ok = min(float(val_m["proper_noun_recall"]), float(ood_m["proper_noun_recall"])) >= 0.50
    kw_ok_all = True
    for k, v in kw_checks.items():
        if v["count"] >= 5 and v["recall"] < 0.60:
            kw_ok_all = False
    # Require at least one probe hit for the canonical val nouns.
    for k in ("val_nerd", "val_glasses", "val_bully"):
        if kw_checks[k]["count"] == 0:
            kw_ok_all = False
    report["noun_checks"] = kw_checks
    report["gate1_pass_noun_heuristic"] = bool(proper_ok and kw_ok_all)
    report["gate1_criteria"] = {
        "proper_noun_recall_min_0.50": proper_ok,
        "keyword_recall_min_0.50_when_count_ge_5": kw_ok_all,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print("\nGATE 1 noun checks:", json.dumps(kw_checks, indent=2))
    print("GATE 1 pass (noun heuristic):", report["gate1_pass_noun_heuristic"], "->", args.out)


if __name__ == "__main__":
    main()
