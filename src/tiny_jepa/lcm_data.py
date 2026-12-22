"""Build single-sentence beat corpus from NPCv2 (train/val) and LimaRP (OOD).

Each sentence beat is 5..25 words. Conversations are split into ordered beat
sequences, keeping turn and beat boundaries; assistant beats with at least one
preceding beat become Stage 2/eval target records with last-8-beat histories.
"""

from __future__ import annotations

import argparse
import glob
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import yaml

from .real_data import clean_text, word_len, save_jsonl, _limarp_system


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def split_sentences(text: str) -> list[str]:
    text = clean_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?…])\s+", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if 5 <= word_len(p) <= 25:
            out.append(p)
    return out


def split_turns_to_beats(turns: list[dict[str, str]], system: str) -> list[dict[str, Any]]:
    beats: list[dict[str, Any]] = []
    for ti, turn in enumerate(turns):
        for bi, s in enumerate(split_sentences(turn["text"])):
            beats.append({
                "role": turn["role"], "text": s, "turn_index": ti,
                "beat_index": bi, "global_index": len(beats),
            })
    return beats


def target_records_from_beats(beats: list[dict[str, Any]], system: str, meta: dict[str, Any],
                              history_window: int = 8) -> list[dict[str, Any]]:
    recs = []
    for i, b in enumerate(beats):
        if b["role"] != "assistant" or i == 0:
            continue
        hist = beats[max(0, i - history_window) : i]
        recs.append({
            **meta,
            "system_excerpt": (system or "")[:300],
            "target": b["text"],
            "target_turn_index": b["turn_index"],
            "target_beat_index": b["beat_index"],
            "target_global_index": i,
            "history": [
                {"role": h["role"], "text": h["text"], "turn_index": h["turn_index"], "beat_index": h["beat_index"]}
                for h in hist
            ],
        })
    return recs


def parse_npcv2_conversation(raw_line: str, conv_id: int) -> tuple[str, list[dict[str, str]]] | None:
    try:
        d = json.loads(raw_line)
    except Exception:
        return None
    msgs = d.get("messages")
    if not isinstance(msgs, list):
        return None
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for j, m in enumerate(msgs):
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).lower()
        c = clean_text(m.get("content") or "")
        if not c:
            continue
        if role == "system":
            system_parts.append(c)
            continue
        if role == "model":
            role = "assistant"
        if role not in ("user", "assistant"):
            continue
        if j == 0 and role == "user" and (c.lower().startswith("system") or "enter roleplay mode" in c.lower()):
            system_parts.append(c)
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] += " " + c
        else:
            turns.append({"role": role, "text": c})
    if not turns:
        return None
    return clean_text(" ".join(system_parts)), turns


def parse_limarp_file(path: Path) -> tuple[str, list[dict[str, str]]] | None:
    try:
        with open(path, encoding="utf-8") as f:
            d = yaml.safe_load(f)
    except Exception:
        return None
    if not isinstance(d, dict) or not isinstance(d.get("conversation"), list):
        return None
    system = clean_text(_limarp_system(d))
    turns: list[dict[str, str]] = []
    names = d.get("names") or {}
    first = str(names.get("<FIRST>", "<FIRST>")) if isinstance(names, dict) else "<FIRST>"
    second = str(names.get("<SECOND>", "<SECOND>")) if isinstance(names, dict) else "<SECOND>"
    for m in d["conversation"]:
        if not isinstance(m, dict):
            continue
        name = str(m.get("name", ""))
        text = clean_text(m.get("text") or "")
        if not text:
            continue
        text = text.replace("<FIRST>", first).replace("<SECOND>", second)
        role = "assistant" if name == "<FIRST>" else "user"
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] += " " + text
        else:
            turns.append({"role": role, "text": text})
    if not turns:
        return None
    return system, turns


def build(args) -> None:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # NPCv2: shuffle line offsets, split 90/10 by conversation.
    t0 = time.time()
    path = Path(args.npcv2)
    lines: list[tuple[int, str]] = []
    with path.open(encoding="utf-8") as f:
        for li, line in enumerate(f):
            if line.strip():
                lines.append((li, line))
    order = list(range(len(lines)))
    rng.shuffle(order)
    stats = {
        "npcv2_lines": len(lines), "npcv2_train_convs": 0, "npcv2_val_convs": 0,
        "npcv2_train_beats": 0, "npcv2_train_targets": 0, "npcv2_val_targets": 0,
        "ae_train_sentences": 0, "limarp_files": 0, "limarp_convs": 0, "limarp_targets": 0,
        "word_len_hist": {},
    }
    ae_seen: set[str] = set()
    ae_train: list[dict[str, Any]] = []
    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    val_episodes: list[dict[str, Any]] = []
    val_splits = 0
    for pos in order:
        li, line = lines[pos]
        parsed = parse_npcv2_conversation(line, li)
        if parsed is None:
            continue
        system, turns = parsed
        beats = split_turns_to_beats(turns, system)
        if not beats:
            continue
        is_val = rng.random() < args.val_frac
        if is_val:
            if len(val_records) >= args.val_targets:
                continue
            recs = target_records_from_beats(beats, system, {
                "dataset": "npcv2", "split": "val", "conversation_id": li,
            }, args.history)
            if not recs:
                continue
            take = recs[: min(args.per_conv_cap_val, args.val_targets - len(val_records))]
            val_records.extend(take)
            val_episodes.append({
                "dataset": "npcv2", "split": "val", "conversation_id": li,
                "system": (system or "")[:2000], "beats": beats,
            })
            stats["npcv2_val_convs"] += 1
            if len(val_records) >= args.val_targets:
                val_splits = 1
        else:
            if len(train_records) >= args.train_targets and len(ae_train) >= args.ae_sentences:
                if val_splits:
                    break
                continue
            if len(train_records) < args.train_targets:
                recs = target_records_from_beats(beats, system, {
                    "dataset": "npcv2", "split": "train", "conversation_id": li,
                }, args.history)
                take = recs[: args.train_targets - len(train_records)]
                train_records.extend(take)
            if len(ae_train) < args.ae_sentences:
                for b in beats:
                    txt = b["text"]
                    if txt in ae_seen:
                        continue
                    ae_seen.add(txt)
                    ae_train.append({
                        "text": txt, "conversation_id": li, "role": b["role"],
                        "turn_index": b["turn_index"], "beat_index": b["beat_index"],
                    })
                    if len(ae_train) >= args.ae_sentences:
                        break
            stats["npcv2_train_convs"] += 1
        if len(train_records) >= args.train_targets and len(ae_train) >= args.ae_sentences and val_splits:
            break
    stats["npcv2_train_beats"] = len(ae_train)
    stats["npcv2_train_targets"] = len(train_records)
    stats["npcv2_val_targets"] = len(val_records)
    stats["ae_train_sentences"] = len(ae_train)
    log(f"NPCv2: {stats['npcv2_train_convs']} train convs, {stats['npcv2_val_convs']} val convs, "
        f"ae_sentences={len(ae_train)}, train_targets={len(train_records)}, val_targets={len(val_records)} "
        f"({time.time()-t0:.0f}s)")

    # LimaRP OOD: shuffle files and collect up to target cap.
    t1 = time.time()
    files = sorted(glob.glob(str(Path(args.limarp_root) / "**" / "*.yaml"), recursive=True))
    rng.shuffle(files)
    ood_records: list[dict[str, Any]] = []
    ood_episodes: list[dict[str, Any]] = []
    stats["limarp_files"] = len(files)
    for fi, fpath in enumerate(files):
        parsed = parse_limarp_file(Path(fpath))
        if parsed is None:
            continue
        system, turns = parsed
        beats = split_turns_to_beats(turns, system)
        if not beats:
            continue
        stats["limarp_convs"] += 1
        recs = target_records_from_beats(beats, system, {
            "dataset": "limarp", "split": "ood", "conversation_id": fi, "source_file": Path(fpath).name,
        }, args.history)
        if not recs:
            continue
        take = recs[: min(args.per_conv_cap_ood, args.ood_targets - len(ood_records))]
        ood_records.extend(take)
        ood_episodes.append({
            "dataset": "limarp", "split": "ood", "conversation_id": fi,
            "system": (system or "")[:2000], "beats": beats,
        })
        if len(ood_records) >= args.ood_targets:
            break
    stats["limarp_targets"] = len(ood_records)
    log(f"LimaRP: {stats['limarp_convs']} convs scanned, ood_targets={len(ood_records)} ({time.time()-t1:.0f}s)")

    save_jsonl(out / "ae_train.jsonl", ae_train)
    save_jsonl(out / "records_train.jsonl", train_records)
    save_jsonl(out / "records_val.jsonl", val_records)
    save_jsonl(out / "records_ood.jsonl", ood_records)
    save_jsonl(out / "episodes_val.jsonl", val_episodes)
    save_jsonl(out / "episodes_ood.jsonl", ood_episodes)
    # Word length summaries (stats only, no raw text).
    for name, rows, key in (("ae_train", ae_train, "text"), ("val", val_records, "target"), ("ood", ood_records, "target")):
        wl = [word_len(r[key]) for r in rows]
        stats[f"{name}_word_len"] = {
            "n": len(wl), "mean": sum(wl) / max(1, len(wl)), "min": min(wl) if wl else 0,
            "max": max(wl) if wl else 0,
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    log(f"wrote {out} stats={json.dumps(stats)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--npcv2", default="data/raw/npcv2/RolePlay-NPC.jsonl")
    p.add_argument("--limarp-root", default="data/raw/limarp/extracted/lima-erp/data")
    p.add_argument("--out", default="data/lcm_sentence")
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--history", type=int, default=8)
    p.add_argument("--ae-sentences", type=int, default=80000)
    p.add_argument("--train-targets", type=int, default=30000)
    p.add_argument("--val-targets", type=int, default=2500)
    p.add_argument("--ood-targets", type=int, default=3000)
    p.add_argument("--per-conv-cap-val", type=int, default=10)
    p.add_argument("--per-conv-cap-ood", type=int, default=10)
    args = p.parse_args()
    build(args)


if __name__ == "__main__":
    main()
