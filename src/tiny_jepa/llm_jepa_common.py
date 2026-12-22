"""Shared SmolLM2 LoRA helpers for the paired plain vs LLM-JEPA experiment."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LLM_NAME = "HuggingFaceTB/SmolLM2-135M"
PRED_TOKENS = ["<|pred0|>", "<|pred1|>", "<|pred2|>", "<|pred3|>"]
HIST_TURNS = 4
HIST_TOKENS = 256
HIST_SYSTEM_TOKENS = 48
TARGET_MAX_TOKENS = 160


class LoRALinear(nn.Module):
    """Frozen bf16 base linear + trainable fp32 low-rank adapter (zero-initialized B)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: int = 32):
        super().__init__()
        self.base = base
        self.r = int(r)
        self.alpha = int(alpha)
        self.scale = float(alpha) / float(r)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(self.r, base.in_features, dtype=torch.float32) * 0.01)
        self.B = nn.Parameter(torch.zeros(base.out_features, self.r, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora = F.linear(F.linear(x.float(), self.A), self.B) * self.scale
        return out + lora.to(dtype=out.dtype)


def build_tokenizer(jepa: bool):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    pred_ids: list[int] = []
    if jepa:
        tok.add_special_tokens({"additional_special_tokens": PRED_TOKENS})
        pred_ids = [int(tok.convert_tokens_to_ids(t)) for t in PRED_TOKENS]
        if any(i is None or i < 0 for i in pred_ids) or len(set(pred_ids)) != len(PRED_TOKENS):
            raise RuntimeError(f"failed to add PRED tokens: {pred_ids}")
    return tok, pred_ids


def build_base_model(device: torch.device, jepa: bool = False, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM

    tok, pred_ids = build_tokenizer(jepa)
    model = AutoModelForCausalLM.from_pretrained(LLM_NAME, dtype=dtype)
    if jepa:
        model.resize_token_embeddings(len(tok))
    model.config.use_cache = False
    model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model, pred_ids


def attach_lora(model: nn.Module, r: int = 16, alpha: int = 32) -> int:
    n = 0
    for layer in model.model.layers:
        for owner, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                if hasattr(owner, name):
                    old = getattr(owner, name)
                    setattr(owner, name, LoRALinear(old, r, alpha).to(device=old.weight.device))
                    n += 1
    for p in model.parameters():
        p.requires_grad_(False)
    for p in lora_params(model):
        p.requires_grad_(True)
    return n


def lora_params(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if n.endswith(".A") or n.endswith(".B")]


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if k.endswith(".A") or k.endswith(".B")}


def load_lora_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_lora = [k for k in missing if k.endswith(".A") or k.endswith(".B")]
    if missing_lora:
        raise RuntimeError(f"missing LoRA keys: {missing_lora[:4]}")
    for p in lora_params(model):
        p.requires_grad_(True)


@torch.no_grad()
def merge_lora_for_inference(model: nn.Module) -> int:
    merged = 0
    for layer in model.model.layers:
        for owner, names in (
            (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
            (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
        ):
            for name in names:
                mod = getattr(owner, name, None)
                if isinstance(mod, LoRALinear):
                    delta = (mod.B @ mod.A) * mod.scale
                    base = mod.base
                    base.weight.data = (base.weight.data.float() + delta).to(base.weight.dtype)
                    setattr(owner, name, base)
                    merged += 1
    return merged


def history_ids(record: dict[str, Any], tok, max_tokens: int = HIST_TOKENS, max_turns: int = HIST_TURNS,
                system_tokens: int = HIST_SYSTEM_TOKENS) -> list[int]:
    """Raw chat/dialogue history: optional system excerpt + last turns + Assistant marker."""
    system = (record.get("system") or "").strip()
    turns_text = "\n".join(
        f"{'User' if h['role'] == 'user' else 'Assistant'}: {h['text']}"
        for h in record.get("history", [])[-max_turns:]
    )
    if system:
        prefix = "System: " + system + "\n"
        full = prefix + turns_text + "\nAssistant:"
    else:
        prefix = ""
        full = turns_text + "\nAssistant:"
    ids = tok(full, add_special_tokens=False).input_ids
    if len(ids) <= max_tokens:
        return ids
    if prefix:
        sys_ids = tok(prefix, add_special_tokens=False).input_ids[:system_tokens]
        rem = max_tokens - len(sys_ids)
        if rem > 0:
            return sys_ids + ids[-rem:]
        return sys_ids[:max_tokens]
    return ids[-max_tokens:]


def target_ids(text: str, tok, max_tokens: int = TARGET_MAX_TOKENS) -> list[int]:
    ids = tok(text, add_special_tokens=False).input_ids[: max_tokens - 1]
    return ids + [tok.eos_token_id]


def target_view_ids(record: dict[str, Any], tok, view_index: int = 0,
                    max_tokens: int = TARGET_MAX_TOKENS) -> list[int]:
    views = record.get("views") or [record["target"]]
    text = views[view_index] if view_index < len(views) and views[view_index] else record["target"]
    return target_ids(text, tok, max_tokens)


def batch_histories(hist_lists: list[list[int]], pad_id: int, device: torch.device,
                    indices: list[int] | None = None):
    if indices is not None:
        hist_lists = [hist_lists[i] for i in indices]
    b = len(hist_lists)
    lh = max(len(x) for x in hist_lists)
    hist = torch.full((b, lh), pad_id, dtype=torch.long)
    hmask = torch.zeros((b, lh), dtype=torch.long)
    for i, h in enumerate(hist_lists):
        hist[i, lh - len(h):] = torch.tensor(h, dtype=torch.long)
        hmask[i, lh - len(h):] = 1
    return hist.to(device), hmask.to(device)


def batch_planner(hist_lists: list[list[int]], target_lists: list[list[int]], pad_id: int,
                  device: torch.device, indices: list[int] | None = None):
    if indices is not None:
        hist_lists = [hist_lists[i] for i in indices]
        target_lists = [target_lists[i] for i in indices]
    hist, hmask = batch_histories(hist_lists, pad_id, device)
    b = len(target_lists)
    lt = max(len(x) for x in target_lists)
    tgt = torch.full((b, lt), pad_id, dtype=torch.long)
    tlabel = torch.full((b, lt), -100, dtype=torch.long)
    tmask = torch.zeros((b, lt), dtype=torch.long)
    for i, t in enumerate(target_lists):
        tgt[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tlabel[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        tmask[i, : len(t)] = 1
    return hist, hmask, tgt.to(device), tlabel.to(device), tmask.to(device)


def batch_views(view_lists: list[list[int]], pad_id: int, device: torch.device,
                indices: list[int] | None = None):
    if indices is not None:
        view_lists = [view_lists[i] for i in indices]
    b = len(view_lists)
    lt = max(len(x) for x in view_lists)
    ids = torch.full((b, lt), pad_id, dtype=torch.long)
    mask = torch.zeros((b, lt), dtype=torch.long)
    for i, t in enumerate(view_lists):
        ids[i, : len(t)] = torch.tensor(t, dtype=torch.long)
        mask[i, : len(t)] = 1
    return ids.to(device), mask.to(device)


def target_selected_loss(model, hist_ids: torch.Tensor, hist_mask: torch.Tensor,
                         tgt_ids: torch.Tensor, tgt_labels: torch.Tensor) -> torch.Tensor:
    """Exact next-token CE on target positions only using hidden states at target offsets."""
    emb = model.get_input_embeddings()
    dtype = emb.weight.dtype
    h = emb(hist_ids).to(dtype)
    t = emb(tgt_ids).to(dtype)
    inputs = torch.cat([h, t], dim=1)
    mask = torch.cat([hist_mask, torch.ones_like(tgt_ids)], dim=1)
    out = model.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
    hidden = out.last_hidden_state
    offset = hist_ids.shape[1]
    max_t = tgt_ids.shape[1]
    sel = hidden[:, offset - 1 : offset - 1 + max_t, :]
    logits = model.lm_head(sel).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_labels.reshape(-1), ignore_index=-100)


@torch.no_grad()
def eval_target_nll(model, hist_lists: list[list[int]], tgt_lists: list[list[int]],
                    pad_id: int, device: torch.device, batch_size: int = 8) -> dict[str, float]:
    was = model.training
    model.eval()
    n = len(hist_lists)
    order = sorted(range(n), key=lambda i: len(hist_lists[i]) + len(tgt_lists[i]))
    total = 0.0
    ntok = 0
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        hi, hm, ti, tl, tm = batch_planner(hist_lists, tgt_lists, pad_id, device, indices=idx)
        loss = target_selected_loss(model, hi, hm, ti, tl)
        k = int((tl != -100).sum().item())
        total += float(loss.float().item()) * k
        ntok += k
    if was:
        model.train()
    nll = total / max(1, ntok)
    return {"token_nll": nll, "perplexity": math.exp(min(nll, 20.0)), "tokens": ntok}


@torch.no_grad()
def mean_pool_hidden(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    emb = model.get_input_embeddings()
    dtype = emb.weight.dtype
    inputs = emb(ids).to(dtype)
    out = model.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
    hs = out.last_hidden_state.float()
    m = mask.float().unsqueeze(-1)
    return (hs * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)


def save_jepa_checkpoint(path: Path, model, run_tag: str, pred_embedding: torch.Tensor | None,
                         config: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "run_tag": run_tag,
        "lora": lora_state_dict(model),
        "pred_embedding": pred_embedding.detach().cpu() if pred_embedding is not None else None,
        "config": config,
    }, path)


def load_jepa_model(path: Path, device: torch.device, run_tag: str | None = None,
                    merge_for_inference: bool = False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    tag = run_tag or ck.get("run_tag")
    jepa = tag == "jepa"
    tok, model, pred_ids = build_base_model(device, jepa=jepa)
    attach_lora(model, r=int(ck["config"].get("lora_r", 16)), alpha=int(ck["config"].get("lora_alpha", 32)))
    load_lora_state(model, ck["lora"])
    pred_emb = ck.get("pred_embedding")
    if jepa and pred_emb is not None:
        pred_emb = pred_emb.to(device=device, dtype=torch.float32)
        pred_emb.requires_grad_(False)
    if merge_for_inference:
        merge_lora_for_inference(model)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model, pred_ids, pred_emb, ck
