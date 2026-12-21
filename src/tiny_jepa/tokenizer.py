from __future__ import annotations

import json
import re
from pathlib import Path

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
STATE = "<state>"
ACT = "<act>"
SPECIALS = [PAD, BOS, EOS, STATE, ACT]
_WORD_RE = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


class WordTokenizer:
    """Whitespace/punctuation tokenizer for the synthetic world.

    A real roleplay corpus would use a BPE tokenizer. Keeping this one explicit
    makes the semantic checks and the small synthetic vocabulary auditable.
    """

    def __init__(self, tokens: list[str]):
        self.itos = list(tokens)
        self.stoi = {token: i for i, token in enumerate(self.itos)}
        self.pad_id = self.stoi[PAD]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.state_id = self.stoi[STATE]
        self.act_id = self.stoi[ACT]

    def __len__(self) -> int:
        return len(self.itos)

    def encode_raw(self, text: str) -> list[int]:
        missing = []
        ids: list[int] = []
        for token in _WORD_RE.findall(text.lower()):
            if token not in self.stoi:
                missing.append(token)
            else:
                ids.append(self.stoi[token])
        if missing:
            raise ValueError(f"Tokenizer is missing tokens: {sorted(set(missing))}")
        return ids

    def encode_encoder(self, text: str, max_len: int, action: str | None = None) -> list[int]:
        ids = [self.bos_id] + self.encode_raw(text)
        if action is not None:
            ids.append(self.act_id)
            ids.extend(self.encode_raw(action))
        ids.append(self.state_id)
        if len(ids) > max_len:
            # Keep the state query and the most recent dialogue tokens.
            ids = ids[: max_len - 1] + [self.state_id]
        return ids

    def encode_decoder(self, text: str, max_len: int) -> list[int]:
        ids = [self.bos_id] + self.encode_raw(text) + [self.eos_id]
        return ids[:max_len]

    def decode(self, ids: list[int], stop_at_eos: bool = True) -> str:
        out: list[str] = []
        for idx in ids:
            if idx in (self.pad_id, self.bos_id):
                continue
            if idx == self.eos_id and stop_at_eos:
                break
            if idx in (self.state_id, self.act_id):
                continue
            out.append(self.itos[idx])
        text = " ".join(out)
        text = re.sub(r"\s+([,.!?;:])", r"\1", text)
        return text.strip()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"itos": self.itos}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "WordTokenizer":
        data = json.loads(Path(path).read_text())
        return cls(data["itos"])

    @classmethod
    def build(cls, texts: list[str]) -> "WordTokenizer":
        words: set[str] = set(SPECIALS)
        for text in texts:
            words.update(_WORD_RE.findall(text.lower()))
        # Put special tokens first, then deterministic sorted lexical tokens.
        ordered = list(SPECIALS) + sorted(words - set(SPECIALS))
        return cls(ordered)


def pad_batch(sequences: list[list[int]], pad_id: int) -> tuple["torch.Tensor", "torch.Tensor"]:
    import torch

    max_len = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), max_len), dtype=torch.bool)
    for i, seq in enumerate(sequences):
        ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = True
    return ids, mask
