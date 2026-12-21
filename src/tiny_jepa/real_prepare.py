"""Prepare NPCv2 train/val + LimaRP OOD records and MarianMT round-trip views."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch

from .real_data import (
    RealTokenizer,
    build_limarp_records,
    build_npcv2_records,
    read_jsonl,
    save_jsonl,
    train_real_tokenizer,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_marian(name: str, device: torch.device, dtype: torch.dtype):
    from huggingface_hub import hf_hub_download
    from transformers import MarianConfig, MarianMTModel, MarianTokenizer

    tok = MarianTokenizer.from_pretrained(name)
    cfg = MarianConfig.from_pretrained(name)
    model = MarianMTModel(cfg).to(dtype=dtype).to(device).eval()
    path = hf_hub_download(name, "pytorch_model.bin")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if "lm_head.weight" not in sd and "model.shared.weight" in sd:
        sd["lm_head.weight"] = sd["model.shared.weight"]
    model.load_state_dict(sd, strict=True)
    return tok, model


def translate_texts(model, tok, texts: list[str], device: torch.device, batch_size: int = 128) -> list[str]:
    out: list[str] = []
    with torch.inference_mode():
        for s in range(0, len(texts), batch_size):
            batch = texts[s : s + batch_size]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
            gen = model.generate(**enc, max_new_tokens=256, num_beams=1, do_sample=False)
            out.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return out


def _read_cache(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[r["key"]] = r["text"]
    return out


def _translate_direction(
    src_name: str,
    dst_name: str,
    input_map: dict[str, str],
    cache_path: Path,
    device: torch.device,
    batch_size: int,
) -> dict[str, str]:
    """Translate unique key->text; resume from an append-only JSONL cache."""
    from transformers import MarianTokenizer  # noqa: F401  (import check)

    cache = _read_cache(cache_path)
    todo = [(k, v) for k, v in input_map.items() if k not in cache]
    todo.sort(key=lambda kv: len(kv[1]))
    log(f"Marian {src_name}: total={len(input_map)} cached={len(cache)} todo={len(todo)}")
    if not todo:
        return cache
    t0 = time.perf_counter()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tok, model = load_marian(src_name, device, dtype)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("a", encoding="utf-8") as f:
        for s in range(0, len(todo), batch_size):
            batch = todo[s : s + batch_size]
            outs = translate_texts(model, tok, [x[1] for x in batch], device, batch_size)
            for (key, _), text in zip(batch, outs):
                cache[key] = text
                f.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
            f.flush()
            if (s // batch_size) % 10 == 0:
                elapsed = time.perf_counter() - t0
                rate = (s + len(batch)) / max(elapsed, 1e-9)
                log(f"  {src_name} {s + len(batch)}/{len(todo)} elapsed={elapsed:.0f}s rate={rate:.1f}/s")
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def _key(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def build_raw(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tok_path = out / "tokenizer.json"
    if tok_path.exists() and not args.retrain_tokenizer:
        tokenizer = RealTokenizer.load(tok_path)
        log(f"loaded tokenizer vocab={len(tokenizer)}")
    else:
        tokenizer = train_real_tokenizer(args.npcv2, tok_path, seed=args.seed, vocab_size=args.vocab_size)
    log("building NPCv2 target records")
    npc = build_npcv2_records(
        args.npcv2, tokenizer, train_cap=args.train_cap, val_cap=args.val_cap,
        seed=args.seed + 1,
    )
    log("building LimaRP OOD records")
    lim = build_limarp_records(args.limarp_root, tokenizer)
    save_jsonl(out / "npc_train_raw.jsonl", npc["train"])
    save_jsonl(out / "npc_val_raw.jsonl", npc["val"])
    save_jsonl(out / "limarp_ood_raw.jsonl", lim["ood"])
    save_jsonl(out / "episodes_val.jsonl", npc["episodes_val"])
    save_jsonl(out / "episodes_ood.jsonl", lim["episodes_ood"])
    meta = {
        "npcv2_stats": npc["stats"], "limarp_stats": lim["stats"],
        "tokenizer_vocab": len(tokenizer), "train_cap": args.train_cap, "val_cap": args.val_cap,
        "seed": args.seed,
    }
    (out / "raw_stats.json").write_text(json.dumps(meta, indent=2))
    log(json.dumps(meta, indent=2))


def translate_views(args) -> None:
    out = Path(args.out)
    files = {"train": out / "npc_train_raw.jsonl", "val": out / "npc_val_raw.jsonl", "ood": out / "limarp_ood_raw.jsonl"}
    records: dict[str, list[dict[str, Any]]] = {k: read_jsonl(p) for k, p in files.items()}
    # Deduplicate target strings across all splits for translation.
    input_map: dict[str, str] = {}
    for rows in records.values():
        for r in rows:
            input_map[_key(r["target"])] = r["target"]
    log(f"unique targets={len(input_map)} total records={sum(len(v) for v in records.values())}")
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    cache_dir = out / "translations"
    cache_dir.mkdir(exist_ok=True)
    cache_de = _translate_direction("Helsinki-NLP/opus-mt-en-de", "de", input_map, cache_dir / "en_de.jsonl", device, args.batch_size)
    de_inputs = {_key(v): v for v in cache_de.values()}
    cache_de_back = _translate_direction("Helsinki-NLP/opus-mt-de-en", "en", de_inputs, cache_dir / "de_en.jsonl", device, args.batch_size)
    cache_fr = _translate_direction("Helsinki-NLP/opus-mt-en-fr", "fr", input_map, cache_dir / "en_fr.jsonl", device, args.batch_size)
    fr_inputs = {_key(v): v for v in cache_fr.values()}
    cache_fr_back = _translate_direction("Helsinki-NLP/opus-mt-fr-en", "en", fr_inputs, cache_dir / "fr_en.jsonl", device, args.batch_size)

    stats: dict[str, dict[str, int]] = {}
    out_names = {"train": "npc_train_views.jsonl", "val": "npc_val_views.jsonl", "ood": "limarp_ood_views.jsonl"}
    for split, rows in records.items():
        for r in rows:
            k = _key(r["target"])
            de_mid = cache_de.get(k, "")
            fr_mid = cache_fr.get(k, "")
            r["views"] = [r["target"], cache_de_back.get(_key(de_mid), ""), cache_fr_back.get(_key(fr_mid), "")]
        save_jsonl(out / out_names[split], rows)
        stats[split] = {
            "n": len(rows),
            "empty_de": sum(not r["views"][1].strip() for r in rows),
            "empty_fr": sum(not r["views"][2].strip() for r in rows),
            "exact_copy_de": sum(r["views"][1].strip().lower() == r["target"].strip().lower() for r in rows),
            "exact_copy_fr": sum(r["views"][2].strip().lower() == r["target"].strip().lower() for r in rows),
        }
        log(f"wrote {split}_views.jsonl n={len(rows)} {stats[split]}")
    (out / "view_stats.json").write_text(json.dumps(stats, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("data/real"))
    parser.add_argument("--npcv2", type=Path, default=Path("data/raw/npcv2/RolePlay-NPC.jsonl"))
    parser.add_argument("--limarp-root", type=Path, default=Path("data/raw/limarp/extracted/lima-erp/data"))
    parser.add_argument("--stage", choices=["raw", "translate"], required=True)
    parser.add_argument("--train-cap", type=int, default=22500)
    parser.add_argument("--val-cap", type=int, default=2500)
    parser.add_argument("--vocab-size", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--retrain-tokenizer", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    if args.stage == "raw":
        build_raw(args)
    else:
        translate_views(args)


if __name__ == "__main__":
    main()
