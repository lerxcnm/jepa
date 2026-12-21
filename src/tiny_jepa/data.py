from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import torch

from .config import ModelConfig
from .tokenizer import WordTokenizer, pad_batch
from .world import CHARACTERS

STYLE_TO_ID = {name: i for i, name in enumerate(CHARACTERS)}


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class DialogueData:
    """Loaded synthetic corpus with tokenized views and grouped counterfactuals."""

    def __init__(self, data_dir: str | Path, cfg: ModelConfig, tokenizer: WordTokenizer | None = None):
        self.dir = Path(data_dir)
        self.cfg = cfg
        self.tokenizer = tokenizer or WordTokenizer.load(self.dir / "tokenizer.json")
        if cfg.vocab_size not in (0, len(self.tokenizer)):
            raise ValueError(f"Config vocab_size={cfg.vocab_size} does not match tokenizer size {len(self.tokenizer)}")
        cfg.vocab_size = len(self.tokenizer)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.nodes = read_jsonl(self.dir / "nodes.jsonl")
        self.edges = read_jsonl(self.dir / "edges.jsonl")
        self.node_by_id = {n["node_id"]: n for n in self.nodes}

        # Tokenize each node view once. View 0 is the state card, views 1..V are
        # dialogue transcripts. Decoder targets are the last spoken lines.
        self.view_ids: list[list[list[int]]] = []
        self.turn_ids: list[list[list[int]]] = []
        for node in self.nodes:
            self.view_ids.append([self.tokenizer.encode_encoder(v, cfg.max_input_len) for v in node["views"]])
            self.turn_ids.append([self.tokenizer.encode_decoder(d["turn"], cfg.max_target_len) for d in node["dialogue_views"]])

        self.by_split: dict[str, list[int]] = defaultdict(list)
        for node in self.nodes:
            self.by_split[node["split"]].append(node["node_id"])

        self.groups: dict[str, list[list[int]]] = defaultdict(list)
        grouped: dict[int, list[int]] = defaultdict(list)
        for edge in self.edges:
            grouped[edge["context_id"]].append(edge["edge_id"])
        for context_id, edge_ids in grouped.items():
            edge_ids = sorted(edge_ids, key=lambda e: self.edges[e]["action_idx"])
            if len(edge_ids) != 5:
                raise ValueError(f"Context {context_id} has {len(edge_ids)} actions, expected 5")
            self.groups[self.edges[edge_ids[0]]["split"]].append(edge_ids)

        self.num_dialogue_views = int(self.meta["dialogue_views"])
        self.num_views = 1 + self.num_dialogue_views
        self.num_styles = len(CHARACTERS)

    def action_input_ids(self, edge_id: int, context_view: int) -> list[int]:
        edge = self.edges[edge_id]
        context = self.nodes[edge["context_id"]]
        return self.tokenizer.encode_encoder(context["views"][context_view], self.cfg.max_input_len, action=edge["action_text"])

    def state_card_plus_dialogue_views(self, node_id: int, k: int, rng: random.Random, card_first: bool = True) -> list[list[int]]:
        views = self.view_ids[node_id]
        if k >= len(views):
            return list(views)
        rest = list(range(1, len(views)))
        rng.shuffle(rest)
        chosen = ([0] if card_first else []) + rest[: k - (1 if card_first else 0)]
        return [views[i] for i in chosen]

    def dialogue_indices(self) -> list[int]:
        return list(range(1, self.num_views))


def pad_encoded(sequences: Sequence[Sequence[int]], pad_id: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ids, mask = pad_batch([list(s) for s in sequences], pad_id)
    return ids.to(device), mask.to(device)


@torch.no_grad()
def encode_views(
    encoder: torch.nn.Module,
    sequences: Sequence[Sequence[int]],
    tokenizer: WordTokenizer,
    batch_size: int,
    device: torch.device,
    use_amp: bool = False,
) -> torch.Tensor:
    """Embed fixed, already-tokenized views. Returns [N, state_dim] on CPU fp32."""
    encoder.eval()
    outs: list[torch.Tensor] = []
    for start in range(0, len(sequences), batch_size):
        chunk = sequences[start : start + batch_size]
        ids, mask = pad_encoded(chunk, tokenizer.pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            z = encoder(ids, mask)
        outs.append(z.float().cpu())
    return torch.cat(outs, dim=0) if outs else torch.empty((0, encoder.cfg.state_dim))


def encode_texts(
    encoder: torch.nn.Module,
    texts: Sequence[str],
    tokenizer: WordTokenizer,
    max_len: int,
    batch_size: int,
    device: torch.device,
    action_texts: Sequence[str] | None = None,
    use_amp: bool = False,
) -> torch.Tensor:
    seqs = [
        tokenizer.encode_encoder(t, max_len, action=None if action_texts is None else action_texts[i])
        for i, t in enumerate(texts)
    ]
    return encode_views(encoder, seqs, tokenizer, batch_size, device, use_amp)


def make_optimizer(params: Iterable[torch.nn.Parameter], lr: float, weight_decay: float) -> torch.optim.AdamW:
    return torch.optim.AdamW([p for p in params if p.requires_grad], lr=lr, weight_decay=weight_decay, betas=(0.9, 0.95))


def cosine_schedule_with_warmup(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> Callable[[int], float]:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.141592653589793)).item())
    return factor
