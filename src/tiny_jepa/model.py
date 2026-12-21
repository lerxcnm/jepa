from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig


def _additive_padding_mask(valid: torch.Tensor) -> torch.Tensor:
    # valid: [B, K] bool. Additive mask broadcastable to [B, H, Q, K].
    neg = torch.finfo(torch.float32).min
    return torch.where(valid[:, None, None, :], torch.zeros(1, dtype=torch.float32, device=valid.device), neg)


class SelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0, causal: bool = False):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        mask: torch.Tensor | None = None
        if valid is not None:
            mask = _additive_padding_mask(valid).to(dtype=q.dtype)
        if self.causal:
            causal = torch.triu(torch.ones((t, t), dtype=torch.bool, device=x.device), diagonal=1)
            causal_mask = torch.zeros((t, t), dtype=q.dtype, device=x.device).masked_fill(causal, torch.finfo(q.dtype).min)
            causal_mask = causal_mask[None, None, :, :]
            mask = causal_mask if mask is None else mask + causal_mask
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.out(y)


class CrossAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        m = memory.shape[1]
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(memory).view(b, m, 2, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).contiguous().view(b, t, d)
        return self.out(y)


class MLP(nn.Module):
    def __init__(self, d_model: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model * mult, bias=False)
        self.fc2 = nn.Linear(d_model * mult, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int, dropout: float, causal: bool, cross: bool = False):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SelfAttention(d_model, n_heads, dropout, causal=causal)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross = CrossAttention(d_model, n_heads, dropout) if cross else None
        self.norm3 = nn.LayerNorm(d_model) if cross else None
        self.ffn = MLP(d_model, ff_mult, dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None, memory: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), valid)
        if self.cross is not None:
            if memory is None:
                raise ValueError("cross-attention block needs memory")
            x = x + self.cross(self.norm2(x), memory)
        x = x + self.ffn(self.norm3(x) if self.cross is not None else self.norm2(x))
        return x


class StateProjector(nn.Module):
    """Projection head: Linear -> LayerNorm -> GELU -> Linear -> LayerNorm.

    The final LayerNorm is per-sample with no learned affine parameters. It
    blocks MSE norm-collapse without using batch statistics, so train/eval
    behavior is identical and it cannot rescale dead coordinates using the
    batch covariance. The output is normalized per sample, never L2-normalized.
    """

    def __init__(self, d_model: int, state_dim: int, l2_normalize: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.fc2 = nn.Linear(d_model, state_dim)
        self.out_norm = nn.LayerNorm(state_dim, elementwise_affine=False)
        self.l2_normalize = bool(l2_normalize)

    def forward(self, x: torch.Tensor, batch_stats: bool = False) -> torch.Tensor:
        # `batch_stats` is retained only so diagnostics can call the same API.
        # LayerNorm has no running statistics and no train/eval drift.
        del batch_stats
        h = F.gelu(self.norm1(self.fc1(x)))
        z = self.out_norm(self.fc2(h))
        return F.normalize(z, dim=-1) if self.l2_normalize else z


class Encoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_input_len, cfg.d_model)
        self.blocks = nn.ModuleList(
            [Block(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout, causal=False) for _ in range(cfg.enc_layers)]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.projector = StateProjector(cfg.d_model, cfg.state_dim, l2_normalize=cfg.projector_l2_normalize)
        self.apply(_init_weights)

    def forward_features(
        self,
        input_ids: torch.Tensor,
        valid: torch.Tensor,
        projector_batch_stats: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (pre-projector backbone state, post-projector latent)."""
        b, t = input_ids.shape
        if t > self.cfg.max_input_len:
            raise ValueError(f"encoder input length {t} exceeds {self.cfg.max_input_len}")
        pos = torch.arange(t, device=input_ids.device)
        x = self.tok(input_ids) + self.pos(pos)[None, :, :]
        if self.cfg.grad_checkpoint and self.training:
            for block in self.blocks:
                x = torch.utils.checkpoint.checkpoint(block, x, valid, use_reentrant=False)
        else:
            for block in self.blocks:
                x = block(x, valid)
        x = self.norm(x)
        lengths = valid.long().sum(dim=-1).clamp_min(1)
        last = x[torch.arange(b, device=x.device), lengths - 1]
        return last, self.projector(last, batch_stats=projector_batch_stats)

    def forward(self, input_ids: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.forward_features(input_ids, valid)[1]


class Predictor(nn.Module):
    """P(z_h, z_a) -> predicted next state latent."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.type_emb = nn.Parameter(torch.zeros(2, cfg.state_dim))
        self.blocks = nn.ModuleList(
            [Block(cfg.state_dim, cfg.pred_heads, cfg.ffn_mult, cfg.dropout, causal=False) for _ in range(cfg.pred_layers)]
        )
        self.norm = nn.LayerNorm(cfg.state_dim)
        self.out = nn.Linear(cfg.state_dim, cfg.state_dim)
        self.apply(_init_weights)

    def forward(self, z_h: torch.Tensor, z_a: torch.Tensor) -> torch.Tensor:
        if z_h.shape != z_a.shape:
            raise ValueError(f"z_h {tuple(z_h.shape)} and z_a {tuple(z_a.shape)} differ")
        x = torch.stack([z_h, z_a], dim=1) + self.type_emb[None, :, :]
        valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        for block in self.blocks:
            x = block(x, valid)
        return self.out(self.norm(x[:, 1]))


class Decoder(nn.Module):
    """Text readout p(turn | predicted latent, style_id).

    No dialogue tokens are inputs. The only link to the world model is the
    latent vector; gradients from this module never enter encoder/predictor.
    """

    def __init__(self, cfg: ModelConfig, num_styles: int):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_target_len, cfg.d_model)
        self.style = nn.Embedding(num_styles, cfg.d_model)
        self.style_to_state = nn.Linear(cfg.d_model, cfg.state_dim)
        self.latent_to_memory = nn.Linear(cfg.state_dim, cfg.memory_tokens * cfg.d_model)
        self.memory_norm = nn.LayerNorm(cfg.d_model)
        self.blocks = nn.ModuleList(
            [
                Block(cfg.d_model, cfg.n_heads, cfg.ffn_mult, cfg.dropout, causal=True, cross=True)
                for _ in range(cfg.dec_layers)
            ]
        )
        self.norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(_init_weights)
        # Tied output head, as in a conventional small autoregressive decoder.
        self.lm_head.weight = self.tok.weight

    def make_memory(self, z: torch.Tensor, style_ids: torch.Tensor) -> torch.Tensor:
        style_h = self.style_to_state(self.style(style_ids))
        h = z + style_h
        mem = self.latent_to_memory(h).view(z.shape[0], self.cfg.memory_tokens, self.cfg.d_model)
        return self.memory_norm(mem)

    def forward(self, input_ids: torch.Tensor, valid: torch.Tensor, z: torch.Tensor, style_ids: torch.Tensor) -> torch.Tensor:
        b, t = input_ids.shape
        if t > self.cfg.max_target_len:
            raise ValueError(f"decoder input length {t} exceeds {self.cfg.max_target_len}")
        pos = torch.arange(t, device=input_ids.device)
        x = self.tok(input_ids) + self.pos(pos)[None, :, :]
        memory = self.make_memory(z, style_ids)
        for block in self.blocks:
            x = block(x, valid, memory)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(
        self,
        z: torch.Tensor,
        style_ids: torch.Tensor,
        bos_id: int,
        eos_id: int,
        max_new_tokens: int,
        greedy: bool = True,
        temperature: float = 1.0,
        top_k: int = 0,
        generator: torch.Generator | None = None,
    ) -> list[list[int]]:
        self.eval()
        b = z.shape[0]
        device = z.device
        ids = torch.full((b, 1), bos_id, dtype=torch.long, device=device)
        done = torch.zeros(b, dtype=torch.bool, device=device)
        memory = self.make_memory(z, style_ids)
        for _ in range(max_new_tokens):
            t = ids.shape[1]
            # The target length includes BOS, matching training sequences.
            if t >= self.cfg.max_target_len:
                break
            pos = torch.arange(t, device=device)
            x = self.tok(ids) + self.pos(pos)[None, :, :]
            valid = torch.ones((b, t), dtype=torch.bool, device=device)
            for block in self.blocks:
                x = block(x, valid, memory)
            logits = self.lm_head(self.norm(x[:, -1]))
            if greedy:
                next_id = logits.argmax(dim=-1)
            else:
                logits = logits / max(temperature, 1e-6)
                if top_k > 0:
                    k = min(top_k, logits.shape[-1])
                    vals, _ = torch.topk(logits, k, dim=-1)
                    cutoff = vals[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                next_id = torch.multinomial(probs, 1, generator=generator).squeeze(-1)
            next_id = torch.where(done, torch.full_like(next_id, eos_id), next_id)
            ids = torch.cat([ids, next_id[:, None]], dim=1)
            done = done | (next_id == eos_id)
            if bool(done.all()):
                break
        return ids[:, 1:].tolist()


def _init_weights(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        if module.weight is not None:
            nn.init.ones_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Parameter):
        nn.init.normal_(module, mean=0.0, std=0.02)


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    params: Iterable[nn.Parameter] = module.parameters()
    return sum(p.numel() for p in params if (p.requires_grad or not trainable_only))


def parameter_report(cfg: ModelConfig, num_styles: int) -> dict[str, int]:
    enc = count_parameters(Encoder(cfg))
    pred = count_parameters(Predictor(cfg))
    dec = count_parameters(Decoder(cfg, num_styles))
    return {"encoder": enc, "predictor": pred, "decoder": dec, "total": enc + pred + dec}


def make_model_bundle(cfg: ModelConfig, num_styles: int) -> tuple[Encoder, Predictor, Decoder]:
    return Encoder(cfg), Predictor(cfg), Decoder(cfg, num_styles)
