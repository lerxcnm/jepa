"""Real-text preprocessing utilities for NPCv2 train/val and LimaRP OOD.

Accepted data policy:
- assistant-only targets following a user turn, 5..100 words;
- system prompt kept as context (max 240 BPE tokens), never a target;
- last 8 dialogue turns retained as history;
- model role normalized to assistant; consecutive same-role turns merged;
- conversations split 90/10 for NPCv2 train/val; LimaRP strictly OOD.
"""

from __future__ import annotations

import glob
import json
import math
import random
import re
from pathlib import Path
from typing import Any

import yaml

from .tokenizer import WordTokenizer  # keep package import compatibility only

SPECIALS = ["<pad>", "<bos>", "<eos>", "<state>", "<act>", "<|system|>", "<|turn|>"]
ROLE_SYSTEM = 0
ROLE_USER = 1
ROLE_ASSISTANT = 2
ROLE_TO_ID = {"system": ROLE_SYSTEM, "user": ROLE_USER, "assistant": ROLE_ASSISTANT}
ID_TO_ROLE = {v: k for k, v in ROLE_TO_ID.items()}


def word_len(text: str) -> int:
    return len(re.findall(r"\S+", text))


def clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def merge_turns(messages: list[dict[str, Any]]) -> tuple[str, list[dict[str, str]]]:
    """Normalize NPCv2-style messages into system text + alternating user/assistant turns."""
    system_parts: list[str] = []
    turns: list[dict[str, str]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", "")).lower()
        text = clean_text(m.get("content") or "")
        if not text:
            continue
        if role == "model":
            role = "assistant"
        if role == "system":
            system_parts.append(text)
            continue
        if role not in ("user", "assistant"):
            continue
        if turns and turns[-1]["role"] == role:
            turns[-1]["text"] = turns[-1]["text"] + " " + text
        else:
            turns.append({"role": role, "text": text})
    return " ".join(system_parts), turns


def filter_and_target_turns(turns: list[dict[str, str]], max_words: int = 100, min_words: int = 5) -> list[int]:
    """Return indices of assistant turns immediately following user turns with 5..100 words."""
    out: list[int] = []
    for i, turn in enumerate(turns):
        if turn["role"] != "assistant" or i == 0 or turns[i - 1]["role"] != "user":
            continue
        wc = word_len(turn["text"])
        if min_words <= wc <= max_words:
            out.append(i)
    return out


def _make_tokenizer(texts: list[str], vocab_size: int = 16384):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIALS + ["<unk>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(texts, trainer=trainer)
    return tok


class RealTokenizer:
    """Thin wrapper over the byte-level BPE tokenizer used for real text."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.pad_id = tokenizer.token_to_id("<pad>")
        self.bos_id = tokenizer.token_to_id("<bos>")
        self.eos_id = tokenizer.token_to_id("<eos>")
        self.state_id = tokenizer.token_to_id("<state>")
        self.act_id = tokenizer.token_to_id("<act>")
        self.system_id = tokenizer.token_to_id("<|system|>")
        self.turn_id = tokenizer.token_to_id("<|turn|>")
        if any(x is None for x in (self.pad_id, self.bos_id, self.eos_id, self.state_id, self.act_id, self.system_id, self.turn_id)):
            raise ValueError("Tokenizer is missing required special tokens")
        self.itos = None  # compatibility sentinel; not used by real code

    def __len__(self) -> int:
        return self.tok.get_vocab_size()

    @classmethod
    def load(cls, path: str | Path) -> "RealTokenizer":
        from tokenizers import Tokenizer

        return cls(Tokenizer.from_file(str(path)))

    @classmethod
    def train(cls, texts: list[str], path: str | Path, vocab_size: int = 16384) -> "RealTokenizer":
        tok = _make_tokenizer(texts, vocab_size=vocab_size)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tok.save(str(path))
        return cls(tok)

    def raw_ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        out: list[int] = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            out.append(int(i))
        return self.tok.decode(out, skip_special_tokens=True).strip()

    def system_ids(self, system: str, budget: int = 240) -> list[int]:
        if not system:
            return []
        return self.raw_ids(system)[:budget]

    def encode_conditioned(self, system: str, turn_text: str, max_len: int, system_budget: int = 240) -> list[int]:
        """[BOS] (<|system|> sys) <|turn|> turn [STATE]."""
        sys_ids = self.system_ids(system, system_budget)
        prefix = [self.bos_id]
        if sys_ids:
            prefix += [self.system_id] + sys_ids
        prefix.append(self.turn_id)
        turn_ids = self.raw_ids(turn_text)
        room = max(1, max_len - len(prefix) - 1)
        return prefix + turn_ids[:room] + [self.state_id]

    def encode_decoder_target(self, text: str, max_len: int) -> list[int]:
        ids = self.raw_ids(text)[: max(0, max_len - 2)]
        return [self.bos_id] + ids + [self.eos_id]

    def truncate_system_text(self, system: str, budget: int = 240) -> tuple[str, bool]:
        if not system:
            return "", False
        ids = self.raw_ids(system)
        if len(ids) <= budget:
            return system, False
        return self.tok.decode(ids[:budget], skip_special_tokens=True).strip(), True


def iter_npcv2_offsets(path: str | Path) -> list[int]:
    offsets = []
    with Path(path).open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            offsets.append(pos)
    return offsets


def load_npcv2_line(path: str | Path, offset: int) -> dict[str, Any] | None:
    with Path(path).open("rb") as f:
        f.seek(offset)
        line = f.readline()
    try:
        return json.loads(line)
    except Exception:
        return None


def train_real_tokenizer(npc_path: str | Path, out_path: str | Path, seed: int = 0, sample_conversations: int = 5000, vocab_size: int = 16384) -> RealTokenizer:
    import numpy as np

    offsets = iter_npcv2_offsets(npc_path)
    rng = random.Random(seed)
    rng.shuffle(offsets)
    texts: list[str] = []
    chars = 0
    for off in offsets[:sample_conversations]:
        r = load_npcv2_line(npc_path, off)
        if not r:
            continue
        for m in r.get("messages") or []:
            c = m.get("content") if isinstance(m, dict) else None
            if isinstance(c, str) and c.strip():
                # Keep tokenizer sample bounded per message.
                t = c[:20000]
                texts.append(t)
                chars += len(t)
    tok = RealTokenizer.train(texts, out_path, vocab_size)
    print(f"tokenizer trained: vocab={len(tok)} chars_sampled={chars:,} messages={len(texts):,}", flush=True)
    return tok


def _record_from_conversation(
    turns: list[dict[str, str]],
    target_idx: int,
    system_trunc: str,
    meta: dict[str, Any],
    history_window: int = 8,
) -> dict[str, Any]:
    target = turns[target_idx]["text"]
    hist = turns[max(0, target_idx - history_window) : target_idx]
    return {
        **meta,
        "system": system_trunc,
        "history": hist,
        "target": target,
        "target_words": word_len(target),
    }


def build_npcv2_records(
    npc_path: str | Path,
    tokenizer: RealTokenizer,
    train_cap: int = 22500,
    val_cap: int = 2500,
    seed: int = 2029,
    max_target_tokens: int = 192,
    system_budget: int = 240,
    history_window: int = 8,
    save_episodes: bool = True,
) -> dict[str, Any]:
    offsets = iter_npcv2_offsets(npc_path)
    rng = random.Random(seed)
    rng.shuffle(offsets)
    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    episodes_val: list[dict[str, Any]] = []
    stats = {
        "total_conversations_valid": 0, "conversations_considered": 0, "conversations_assigned_train": 0,
        "conversations_assigned_val": 0, "targets_seen": 0, "targets_too_long_tokens": 0,
        "targets_kept_train": 0, "targets_kept_val": 0, "system_truncated": 0, "targets_with_system": 0,
        "conversation_ids_train": 0, "conversation_ids_val": 0,
    }
    conv_id = -1
    for off in offsets:
        r = load_npcv2_line(npc_path, off)
        conv_id += 1
        if not r:
            continue
        stats["total_conversations_valid"] += 1
        system, turns = merge_turns(r.get("messages") or [])
        if not turns:
            continue
        idxs = filter_and_target_turns(turns)
        if not idxs:
            continue
        stats["conversations_considered"] += 1
        is_val = rng.random() < 0.10
        if is_val and len(val) >= val_cap:
            continue
        if (not is_val) and len(train) >= train_cap:
            continue
        sys_text, was_trunc = tokenizer.truncate_system_text(system, system_budget)
        kept_conv = False
        for idx in idxs:
            if is_val and len(val) >= val_cap:
                break
            if (not is_val) and len(train) >= train_cap:
                break
            stats["targets_seen"] += 1
            target = turns[idx]["text"]
            target_tokens = len(tokenizer.raw_ids(target))
            if target_tokens > max_target_tokens - 2:
                stats["targets_too_long_tokens"] += 1
                continue
            rec = _record_from_conversation(
                turns, idx, sys_text,
                {"dataset": "npcv2", "split": "val" if is_val else "train", "conversation_id": conv_id,
                 "target_turn_index": idx},
                history_window,
            )
            rec["system_truncated"] = bool(was_trunc)
            rec["target_tokens"] = target_tokens
            if sys_text:
                stats["targets_with_system"] += 1
            if was_trunc:
                stats["system_truncated"] += 1
            if is_val:
                val.append(rec)
            else:
                train.append(rec)
            kept_conv = True
            if len(train) >= train_cap and len(val) >= val_cap:
                break
        if kept_conv:
            if is_val:
                stats["conversations_assigned_val"] += 1
                if save_episodes and len(episodes_val) < 1500:
                    episodes_val.append({
                        "dataset": "npcv2", "split": "val", "conversation_id": conv_id,
                        "system": sys_text, "turns": turns,
                    })
            else:
                stats["conversations_assigned_train"] += 1
        if len(train) >= train_cap and len(val) >= val_cap:
            break
    stats["targets_kept_train"] = len(train)
    stats["targets_kept_val"] = len(val)
    return {"train": train, "val": val, "episodes_val": episodes_val, "stats": stats}


def _limarp_system(d: dict[str, Any]) -> str:
    names = d.get("names") or {}
    persona = d.get("persona") or {}
    scenario = d.get("scenario") or ""
    parts = []
    if isinstance(names, dict) and names:
        parts.append("Names: " + "; ".join(f"{k} is {v}" for k, v in names.items() if isinstance(v, str)))
    if isinstance(persona, dict) and persona:
        parts.append("Personas: " + " ".join(f"{k}: {v}" for k, v in persona.items() if isinstance(v, str)))
    if isinstance(scenario, str) and scenario.strip():
        parts.append("Scenario: " + scenario.strip())
    return " ".join(parts)


def build_limarp_records(
    root: str | Path,
    tokenizer: RealTokenizer,
    max_target_tokens: int = 192,
    system_budget: int = 240,
    history_window: int = 8,
    save_episodes: bool = True,
) -> dict[str, Any]:
    files = sorted(glob.glob(str(Path(root) / "**" / "*.yaml"), recursive=True))
    records: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    stats = {"files": len(files), "parsed": 0, "bad": 0, "targets_candidates": 0,
             "targets_too_long_tokens": 0, "kept": 0, "system_truncated": 0, "targets_with_system": 0}
    for fi, path in enumerate(files):
        try:
            with open(path, encoding="utf-8") as f:
                d = yaml.safe_load(f)
        except Exception:
            stats["bad"] += 1
            continue
        if not isinstance(d, dict) or not isinstance(d.get("conversation"), list):
            stats["bad"] += 1
            continue
        stats["parsed"] += 1
        system = clean_text(_limarp_system(d))
        sys_text, was_trunc = tokenizer.truncate_system_text(system, system_budget)
        turns: list[dict[str, str]] = []
        for m in d["conversation"]:
            if not isinstance(m, dict):
                continue
            name = str(m.get("name", ""))
            text = clean_text(m.get("text") or "")
            if not text:
                continue
            role = "assistant" if name == "<FIRST>" else ("user" if name == "<SECOND>" else "user")
            if turns and turns[-1]["role"] == role:
                turns[-1]["text"] += " " + text
            else:
                turns.append({"role": role, "text": text})
        idxs = filter_and_target_turns(turns)
        if not idxs:
            continue
        kept_conv = False
        for idx in idxs:
            stats["targets_candidates"] += 1
            target = turns[idx]["text"]
            target_tokens = len(tokenizer.raw_ids(target))
            if target_tokens > max_target_tokens - 2:
                stats["targets_too_long_tokens"] += 1
                continue
            rec = _record_from_conversation(
                turns, idx, sys_text,
                {"dataset": "limarp", "split": "ood", "conversation_id": fi, "target_turn_index": idx},
                history_window,
            )
            rec["system_truncated"] = bool(was_trunc)
            rec["target_tokens"] = target_tokens
            if sys_text:
                stats["targets_with_system"] += 1
            if was_trunc:
                stats["system_truncated"] += 1
            records.append(rec)
            kept_conv = True
        if kept_conv:
            if save_episodes:
                episodes.append({"dataset": "limarp", "split": "ood", "conversation_id": fi,
                                 "system": sys_text, "turns": turns})
    stats["kept"] = len(records)
    return {"ood": records, "episodes_ood": episodes, "stats": stats}


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out
