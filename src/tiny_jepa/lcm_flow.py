"""Conditional Flow Matching latent predictor over 8 sentence-beat latents (CFG-trained)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * ff_mult, d_model),
        )

    def forward(self, x: torch.Tensor, valid: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        out, _ = self.attn(h, h, h, attn_mask=causal_mask, key_padding_mask=~valid, need_weights=False)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        x = x + out * valid[..., None]
        x = x + self.ff(self.norm2(x)) * valid[..., None]
        return x


class CausalContextEncoder(nn.Module):
    def __init__(self, latent_dim: int = 512, d_model: int = 256, n_layers: int = 4,
                 n_heads: int = 4, ff_mult: int = 4, max_history: int = 8, dropout: float = 0.1):
        super().__init__()
        self.max_history = max_history
        self.in_proj = nn.Linear(latent_dim, d_model)
        self.pos_emb = nn.Parameter(torch.randn(max_history, d_model) * 0.02)
        self.role_emb = nn.Embedding(2, d_model)
        self.blocks = nn.ModuleList([
            CausalBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.register_buffer(
            "causal_mask",
            torch.triu(torch.ones(max_history, max_history, dtype=torch.bool), diagonal=1),
            persistent=False,
        )

    def forward(self, hist_latents: torch.Tensor, hist_valid: torch.Tensor,
                hist_roles: torch.Tensor) -> torch.Tensor:
        b, h, _ = hist_latents.shape
        valid = hist_valid.bool()
        roles = hist_roles.long().clamp(0, 1)
        x = self.in_proj(hist_latents.float()) + self.pos_emb[:h].unsqueeze(0) + self.role_emb(roles)
        x = x * valid[..., None].float()
        for block in self.blocks:
            x = block(x, valid, self.causal_mask[:h, :h])
        x = self.norm(x) * valid[..., None].float()
        return x


class CrossBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * ff_mult), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(d_model * ff_mult, d_model),
        )

    def forward(self, x: torch.Tensor, context: torch.Tensor, ctx_valid: torch.Tensor) -> torch.Tensor:
        q = self.norm_q(x)
        kv = self.norm_kv(context)
        out, _ = self.attn(q, kv, kv, key_padding_mask=~ctx_valid, need_weights=False)
        out = torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        x = x + out
        x = x + self.ff(self.norm2(x))
        return x


class VelocityNet(nn.Module):
    def __init__(self, latent_dim: int = 512, d_model: int = 256, time_dim: int = 128,
                 n_layers: int = 2, n_heads: int = 4, ff_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.d_model = d_model
        self.time_dim = time_dim
        self.time_freqs = torch.exp(torch.linspace(0.0, math.log(1000.0), time_dim // 2))
        self.z_proj = nn.Linear(latent_dim, d_model)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model),
        )
        self.null_context = nn.Parameter(torch.zeros(1, 1, d_model))
        self.blocks = nn.ModuleList([
            CrossBlock(d_model, n_heads, ff_mult, dropout) for _ in range(n_layers)
        ])
        self.out = nn.Linear(d_model, latent_dim)

    def time_embedding(self, tau: torch.Tensor) -> torch.Tensor:
        tau = tau.reshape(-1).float()
        freqs = self.time_freqs.to(device=tau.device, dtype=tau.dtype)
        args = tau[:, None] * freqs[None, :] * (2.0 * math.pi)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

    def forward(self, z_tau: torch.Tensor, tau: torch.Tensor, context: torch.Tensor | None,
                ctx_valid: torch.Tensor | None, context_len: int = 8,
                drop_context: torch.Tensor | None = None) -> torch.Tensor:
        b = z_tau.shape[0]
        device = z_tau.device
        if context is None:
            context = self.null_context.expand(b, context_len, -1)
            ctx_valid = torch.ones((b, context_len), dtype=torch.bool, device=device)
        else:
            ctx_valid = ctx_valid.bool().to(device)
            if drop_context is not None:
                dm = drop_context.bool().to(device)
                null_ctx = self.null_context.expand_as(context)
                context = torch.where(dm.view(b, 1, 1), null_ctx, context)
                ctx_valid = torch.where(dm.view(b, 1), torch.ones_like(ctx_valid), ctx_valid)
        x = self.z_proj(z_tau.float()) + self.time_mlp(self.time_embedding(tau))
        x = x.unsqueeze(1)
        for block in self.blocks:
            x = block(x, context, ctx_valid)
        return self.out(x.squeeze(1))


class LatentFlowModel(nn.Module):
    def __init__(self, latent_dim: int = 512, history: int = 8, d_model: int = 256,
                 ctx_layers: int = 4, vel_layers: int = 2, n_heads: int = 4,
                 ff_mult: int = 4, time_dim: int = 128, dropout: float = 0.1,
                 cfg_dropout: float = 0.1):
        super().__init__()
        self.latent_dim = latent_dim
        self.history = history
        self.cfg_dropout = float(cfg_dropout)
        self.context_encoder = CausalContextEncoder(
            latent_dim, d_model, ctx_layers, n_heads, ff_mult, history, dropout,
        )
        self.velocity = VelocityNet(
            latent_dim, d_model, time_dim, vel_layers, n_heads, ff_mult, dropout,
        )

    def flow_loss(self, hist_latents: torch.Tensor, hist_valid: torch.Tensor,
                  hist_roles: torch.Tensor, z1: torch.Tensor, eps: torch.Tensor | None = None,
                  tau: torch.Tensor | None = None, drop_context: torch.Tensor | None = None) -> torch.Tensor:
        b = z1.shape[0]
        if eps is None:
            eps = torch.randn_like(z1)
        if tau is None:
            tau = torch.rand((b,), device=z1.device, dtype=z1.dtype)
        tau_b = tau.reshape(b, 1)
        z_tau = (1.0 - tau_b) * eps + tau_b * z1
        ctx = self.context_encoder(hist_latents, hist_valid, hist_roles)
        v = self.velocity(z_tau, tau, ctx, hist_valid, context_len=hist_latents.shape[1], drop_context=drop_context)
        return F.mse_loss(v, z1 - eps)

    def velocity_from_context(self, z: torch.Tensor, tau: torch.Tensor, ctx: torch.Tensor,
                              ctx_valid: torch.Tensor, cfg_scale: float = 1.0) -> torch.Tensor:
        v_cond = self.velocity(z, tau, ctx, ctx_valid, context_len=ctx.shape[1])
        if cfg_scale == 1.0:
            return v_cond
        v_uncond = self.velocity(z, tau, None, None, context_len=ctx.shape[1])
        return v_uncond + float(cfg_scale) * (v_cond - v_uncond)

    @torch.no_grad()
    def sample(self, hist_latents: torch.Tensor, hist_valid: torch.Tensor, hist_roles: torch.Tensor,
               cfg_scale: float = 1.0, steps: int = 16, solver: str = "heun", seed: int = 1,
               batch_size: int = 256, device: torch.device | None = None,
               unconditional: bool = False) -> torch.Tensor:
        was = self.training
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        n, H = hist_latents.shape[:2]
        out = torch.empty((n, self.latent_dim), dtype=torch.float32)
        g = torch.Generator(device=device).manual_seed(int(seed))
        for s in range(0, n, batch_size):
            sl = slice(s, min(s + batch_size, n))
            hl = hist_latents[sl].float().to(device)
            hv = hist_valid[sl].bool().to(device)
            hr = hist_roles[sl].long().to(device)
            b = hl.shape[0]
            ctx = None if unconditional else self.context_encoder(hl, hv, hr)
            x = torch.randn((b, self.latent_dim), device=device, dtype=torch.float32, generator=g)

            def vf(xx, tt):
                if unconditional:
                    return self.velocity(xx, tt, None, None, context_len=H)
                return self.velocity_from_context(xx, tt, ctx, hv, cfg_scale)

            dt = 1.0 / float(steps)
            for i in range(steps):
                t0 = torch.full((b,), i * dt, device=device, dtype=torch.float32)
                if solver == "euler":
                    x = x + dt * vf(x, t0)
                elif solver == "heun":
                    v1 = vf(x, t0)
                    x_pred = x + dt * v1
                    t1 = torch.full((b,), min(1.0, (i + 1) * dt), device=device, dtype=torch.float32)
                    v2 = vf(x_pred, t1)
                    x = x + 0.5 * dt * (v1 + v2)
                else:
                    raise ValueError(f"unknown solver {solver}")
            out[sl] = x.float().cpu()
        if was:
            self.train()
        return out


def save_flow(path: str | Path, model: LatentFlowModel, config: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": {
            "latent_dim": model.latent_dim, "history": model.history,
            "d_model": model.context_encoder.in_proj.out_features,
            "ctx_layers": len(model.context_encoder.blocks),
            "vel_layers": len(model.velocity.blocks),
            "n_heads": model.context_encoder.blocks[0].attn.num_heads,
            "ff_mult": model.context_encoder.blocks[0].ff[0].out_features // model.velocity.d_model,
            "dropout": model.context_encoder.blocks[0].attn.dropout,
            "time_dim": model.velocity.time_dim,
            "cfg_dropout": model.cfg_dropout,
            **config,
        },
    }, path)


def load_flow(path: str | Path, device: torch.device) -> tuple[LatentFlowModel, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    model = LatentFlowModel(
        latent_dim=int(cfg.get("latent_dim", 512)), history=int(cfg.get("history", 8)),
        d_model=int(cfg.get("d_model", 256)), ctx_layers=int(cfg.get("ctx_layers", 4)),
        vel_layers=int(cfg.get("vel_layers", 2)), n_heads=int(cfg.get("n_heads", 4)),
        ff_mult=int(cfg.get("ff_mult", 4)), time_dim=int(cfg.get("time_dim", 128)),
        dropout=float(cfg.get("dropout", 0.1)),
        cfg_dropout=float(cfg.get("cfg_dropout", 0.1)),
    )
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
