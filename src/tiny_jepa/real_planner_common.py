"""History-conditioned SmolLM2 mouth with JEPA soft prefix and optional LoRA.

Sequence layout for every example:
    [left-padded raw dialogue history tokens] [N soft prefix tokens from z] [target tokens]
Loss/labels are computed only on the target tokens.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .real_mouth import LLM_NAME, PrefixProjector

PLANNER_LLM = LLM_NAME
HIST_TURNS = 4
HIST_TOKENS = 256
HIST_SYSTEM_TOKENS = 48
TARGET_MAX_TOKENS = 160


def history_mean_latents(hist_latents: torch.Tensor, hist_valid: torch.Tensor) -> torch.Tensor:
    """Mean of valid history latents per example (left-padded history supported)."""
    w = hist_valid.float().unsqueeze(-1)
    return (hist_latents.float() * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)


def stage3_input(z_raw: torch.Tensor, hmean: torch.Tensor | None, mode: str) -> torch.Tensor:
    """Build the latent input to the Stage 3 prefix projector.

    raw          : z
    history-mean : z - mean(valid history latents)
    dual         : concat([z, z - mean(valid history latents)])
    """
    z = z_raw.float()
    if mode == "raw":
        return z
    if hmean is None:
        raise ValueError(f"history mean required for mode {mode}")
    hm = hmean.float()
    centered = z - hm
    if mode == "history-mean":
        return centered
    if mode == "dual":
        return torch.cat([z, centered], dim=-1)
    raise ValueError(f"unknown Stage 3 input mode: {mode}")


def stage3_input_dim(state_dim: int, mode: str) -> int:
    return state_dim * 2 if mode == "dual" else state_dim


def history_ids(record: dict[str, Any], tok, max_tokens: int = HIST_TOKENS, max_turns: int = HIST_TURNS) -> list[int]:
    """Raw recent dialogue: optional system excerpt + last turns + ``Assistant:`` marker.

    The system excerpt is capped at HIST_SYSTEM_TOKENS and the final sequence is
    capped at max_tokens by keeping the most recent suffix (turns) rather than the
    oldest text.
    """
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
        sys_ids = tok(prefix, add_special_tokens=False).input_ids[:HIST_SYSTEM_TOKENS]
        rem = max_tokens - len(sys_ids)
        if rem > 0:
            return sys_ids + ids[-rem:]
        return sys_ids[:max_tokens]
    return ids[-max_tokens:]


def target_ids(record: dict[str, Any], tok, max_tokens: int = TARGET_MAX_TOKENS) -> list[int]:
    ids = tok(record["target"], add_special_tokens=False).input_ids[: max_tokens - 1]
    return ids + [tok.eos_token_id]


class LoRALinear(nn.Module):
    """Frozen bf16 base linear + trainable fp32 low-rank adapter."""

    def __init__(self, base: nn.Linear, r: int = 8, alpha: int = 16):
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


class SmolPlannerMouth(nn.Module):
    def __init__(self, state_dim: int = 128, n_prefix: int = 16, lora_r: int = 0,
                 lora_alpha: int = 16, base_dtype: torch.dtype = torch.bfloat16,
                 zero_anchor_prefix: bool = False, zero_anchor_sigma: float = 0.0):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.llm = AutoModelForCausalLM.from_pretrained(PLANNER_LLM, dtype=base_dtype)
        self.llm.config.use_cache = False
        self.hidden = int(self.llm.config.hidden_size)
        self.n_prefix = int(n_prefix)
        self.lora_r = 0
        self.lora_alpha = int(lora_alpha)
        self.zero_anchor_prefix = bool(zero_anchor_prefix)
        self.zero_anchor_sigma = float(zero_anchor_sigma)
        self.projector = PrefixProjector(state_dim, self.n_prefix, self.hidden, inner=512)
        if lora_r > 0:
            self.attach_lora(lora_r, lora_alpha)

    def attach_lora(self, r: int = 8, alpha: int = 16) -> None:
        if self.lora_r > 0:
            return
        for layer in self.llm.model.layers:
            for owner, names in (
                (layer.self_attn, ("q_proj", "k_proj", "v_proj", "o_proj")),
                (layer.mlp, ("gate_proj", "up_proj", "down_proj")),
            ):
                for name in names:
                    if hasattr(owner, name):
                        setattr(owner, name, LoRALinear(getattr(owner, name), r, alpha))
        self.lora_r = int(r)
        self.lora_alpha = int(alpha)

    def freeze_base(self) -> None:
        for n, p in self.llm.named_parameters():
            if n.endswith(".A") or n.endswith(".B"):
                continue
            p.requires_grad_(False)

    def lora_params(self) -> list[nn.Parameter]:
        return [p for n, p in self.llm.named_parameters() if n.endswith(".A") or n.endswith(".B")]

    def trainable_llm_params(self) -> list[nn.Parameter]:
        return [p for p in self.llm.parameters() if p.requires_grad]

    def lora_state_dict(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.llm.state_dict().items() if k.endswith(".A") or k.endswith(".B")}

    @torch.no_grad()
    def merge_lora_for_inference(self) -> None:
        """Fold LoRA deltas into the frozen base linears for fast generation.

        Mathematically equivalent to base(x) + scale * B(A(x)) up to bf16
        rounding of the folded base weight. Intended for eval/inference only.
        """
        if self.lora_r == 0:
            return
        for layer in self.llm.model.layers:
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
        self.lora_r = 0

    def enable_gradient_checkpointing(self) -> None:
        self.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        # Ensure the inner model flag is set when calling self.llm.model directly.
        self.llm.model.gradient_checkpointing = True

    def prefix(self, z: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        zf = z.float()
        p = self.projector(zf)
        if self.zero_anchor_prefix:
            p0 = self.projector(torch.zeros((1, zf.shape[-1]), device=zf.device, dtype=torch.float32))
            if self.zero_anchor_sigma > 0:
                # Smooth zero anchor: equals 1 at z=0 and is numerically zero for real latents (norm>0.6).
                gate = torch.exp(-((zf.norm(dim=-1, keepdim=True) / self.zero_anchor_sigma) ** 2)).unsqueeze(-1)
                p = p - gate * p0
            else:
                # Exact zero anchor: MLP(z) - MLP(0).
                p = p - p0
        return p.to(dtype=dtype)

    def forward(self, z: torch.Tensor, hist_ids: torch.Tensor, hist_mask: torch.Tensor,
                tgt_ids: torch.Tensor, tgt_labels: torch.Tensor, tgt_mask: torch.Tensor) -> torch.Tensor:
        emb = self.llm.get_input_embeddings()
        dtype = emb.weight.dtype
        h = emb(hist_ids).to(dtype)
        p = self.prefix(z, dtype)
        t = emb(tgt_ids).to(dtype)
        inputs = torch.cat([h, p, t], dim=1)
        mask = torch.cat([
            hist_mask.long(),
            torch.ones((z.shape[0], self.n_prefix), dtype=torch.long, device=z.device),
            tgt_mask.long(),
        ], dim=1)
        out = self.llm.model(inputs_embeds=inputs, attention_mask=mask, use_cache=False)
        hidden = out.last_hidden_state
        offset = hist_ids.shape[1] + self.n_prefix
        max_t = tgt_ids.shape[1]
        # Logit at position (offset - 1 + j) predicts target token j.
        sel = hidden[:, offset - 1 : offset - 1 + max_t, :]
        logits = self.llm.lm_head(sel).float()
        return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_labels.reshape(-1), ignore_index=-100)

    @torch.no_grad()
    def nll(self, z: torch.Tensor, hist_ids: torch.Tensor, hist_mask: torch.Tensor,
            tgt_ids: torch.Tensor, tgt_labels: torch.Tensor, tgt_mask: torch.Tensor) -> tuple[float, int]:
        was = self.training
        self.eval()
        loss = self.forward(z, hist_ids, hist_mask, tgt_ids, tgt_labels, tgt_mask)
        n = int((tgt_labels != -100).sum().item())
        if was:
            self.train()
        return float(loss.float().item()) * n, n

    @torch.no_grad()
    def generate(self, z: torch.Tensor, hist_ids: torch.Tensor, hist_mask: torch.Tensor, eos_id: int,
                 max_new_tokens: int = 120, do_sample: bool = True, temperature: float = 0.8,
                 top_p: float = 0.9, repetition_penalty: float = 1.15,
                 generator: torch.Generator | None = None) -> list[list[int]]:
        was = self.training
        self.eval()
        emb = self.llm.get_input_embeddings()
        dtype = emb.weight.dtype
        prompt = torch.cat([emb(hist_ids).to(dtype), self.prefix(z, dtype)], dim=1)
        attn = torch.cat([
            hist_mask.long(),
            torch.ones((z.shape[0], self.n_prefix), dtype=torch.long, device=z.device),
        ], dim=1)
        kw = dict(inputs_embeds=prompt, attention_mask=attn, max_new_tokens=max_new_tokens,
                  do_sample=do_sample, pad_token_id=eos_id, eos_token_id=eos_id, use_cache=True)
        if do_sample:
            kw.update(temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty)
            if generator is not None:
                seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator,
                                         device=generator.device).item())
                torch.manual_seed(seed)
        out = self.llm.generate(**kw)
        if was:
            self.train()
        return out.detach().cpu().tolist()


def batch_histories(hist_lists: list[list[int]], pad_id: int, device: torch.device,
                    indices: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    if indices is not None:
        hist_lists = [hist_lists[i] for i in indices]
    b = len(hist_lists)
    lh = max(len(x) for x in hist_lists)
    hist = torch.full((b, lh), pad_id, dtype=torch.long)
    hmask = torch.zeros((b, lh), dtype=torch.long)
    for i, h in enumerate(hist_lists):
        # Left-pad history so valid tokens abut the soft prefix.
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


def save_planner_checkpoint(path: str | Path, mouth: SmolPlannerMouth, config: dict[str, Any],
                            extra: dict[str, Any] | None = None) -> None:
    payload = {
        "projector": {k: v.detach().cpu() for k, v in mouth.projector.state_dict().items()},
        "lora": mouth.lora_state_dict() if mouth.lora_r > 0 else {},
        "config": {
            "n_prefix": mouth.n_prefix,
            "lora_r": mouth.lora_r,
            "lora_alpha": mouth.lora_alpha,
            "zero_anchor_prefix": mouth.zero_anchor_prefix,
            "zero_anchor_sigma": mouth.zero_anchor_sigma,
            **config,
        },
        "extra": extra or {},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_planner_checkpoint(path: str | Path, device: torch.device,
                            state_dim: int = 128) -> tuple[SmolPlannerMouth, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck.get("config", {}))
    r = int(cfg.get("lora_r", 0))
    mouth = SmolPlannerMouth(
        state_dim=state_dim,
        n_prefix=int(cfg.get("n_prefix", 16)),
        lora_r=r,
        lora_alpha=int(cfg.get("lora_alpha", 16)),
        zero_anchor_prefix=bool(cfg.get("zero_anchor_prefix", False)),
        zero_anchor_sigma=float(cfg.get("zero_anchor_sigma", 0.0)),
    )
    mouth.projector.load_state_dict(ck["projector"])
    if r > 0 and ck.get("lora"):
        missing, unexpected = mouth.llm.load_state_dict(ck["lora"], strict=False)
        lora_unloaded = [k for k in missing if k.endswith(".A") or k.endswith(".B")]
        if lora_unloaded:
            raise RuntimeError(f"missing LoRA params in checkpoint: {lora_unloaded[:4]}")
    mouth.freeze_base()
    for p in mouth.projector.parameters():
        p.requires_grad_(False)
    mouth.eval()
    mouth.to(device)
    return mouth, ck


def planner_config_from_checkpoint(path: str | Path) -> dict[str, Any]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return dict(ck.get("config", {}))
