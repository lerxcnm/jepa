"""Real-text components: causal history predictor, causal policy, and VQ-IDM."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .model import Block, _init_weights, count_parameters


class HistoryCore(nn.Module):
    """Causal Transformer over [optional left-padded turn latents, optional code]."""

    def __init__(self, d_state: int, d_model: int, n_layers: int, n_heads: int, max_history: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.max_history = max_history
        self.input_proj = nn.Linear(d_state, d_model)
        self.role_emb = nn.Embedding(2, d_model)   # 0 user, 1 assistant
        self.type_emb = nn.Embedding(2, d_model)   # 0 turn latent, 1 code
        self.pos_emb = nn.Embedding(max_history + 1, d_model)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, ff_mult, dropout, causal=True) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.apply(_init_weights)

    def forward(
        self,
        states: torch.Tensor,
        roles: torch.Tensor,
        valid: torch.Tensor,
        code_vec: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, h, d = states.shape
        if h > self.max_history:
            raise ValueError(f"history length {h} exceeds max_history={self.max_history}")
        seq = states
        mask = valid
        if code_vec is not None:
            seq = torch.cat([states, code_vec[:, None, :]], dim=1)
            mask = torch.cat([valid, torch.ones((b, 1), dtype=torch.bool, device=valid.device)], dim=1)
        t = seq.shape[1]
        x = self.input_proj(seq)
        type_ids = torch.zeros((b, t), dtype=torch.long, device=states.device)
        if code_vec is not None:
            type_ids[:, -1] = 1
        role_ids = torch.zeros((b, t), dtype=torch.long, device=states.device)
        role_ids[:, :h] = roles
        pos = torch.arange(t, device=states.device)
        x = x + self.role_emb(role_ids) + self.type_emb(type_ids) + self.pos_emb(pos)[None, :, :]
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x)


class RealHistoryPredictor(nn.Module):
    def __init__(self, cfg: ModelConfig, max_history: int = 8, d_model: int = 256):
        super().__init__()
        self.max_history = max_history
        self.core = HistoryCore(
            cfg.state_dim, d_model, cfg.pred_layers, cfg.pred_heads,
            max_history, cfg.ffn_mult, cfg.dropout,
        )
        self.out = nn.Linear(d_model, cfg.state_dim)
        self.apply(_init_weights)

    def forward(self, states, roles, valid, code_vec):
        x = self.core(states, roles, valid, code_vec=code_vec)
        return self.out(x[:, -1])


class RealPolicy(nn.Module):
    def __init__(self, cfg: ModelConfig, num_codes: int, max_history: int = 8, d_model: int = 128, n_layers: int = 2):
        super().__init__()
        self.core = HistoryCore(
            cfg.state_dim, d_model, n_layers, cfg.pred_heads,
            max_history, cfg.ffn_mult, cfg.dropout,
        )
        self.head = nn.Linear(d_model, num_codes)
        self.apply(_init_weights)

    def forward(self, states, roles, valid) -> torch.Tensor:
        x = self.core(states, roles, valid, code_vec=None)
        # Last position is always a valid turn latent for left-padded histories.
        return self.head(x[:, -1])


class VQIDM(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * state_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, state_dim),
        )
        self.apply(_init_weights)

    def forward(self, z_prev: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(torch.cat([z_prev, z_next], dim=-1)), dim=-1)


class RealVQModel(nn.Module):
    def __init__(self, cfg: ModelConfig, num_codes: int = 32, max_history: int = 8, predictor_dim: int = 256):
        super().__init__()
        self.cfg = cfg
        self.num_codes = num_codes
        self.max_history = max_history
        self.state_dim = cfg.state_dim
        self.idm = VQIDM(self.state_dim)
        self.codebook = nn.Parameter(torch.randn(num_codes, self.state_dim))
        self.predictor = RealHistoryPredictor(cfg, max_history=max_history, d_model=predictor_dim)

    def quantize(self, h: torch.Tensor):
        dist = torch.cdist(h, self.codebook, p=2).square()
        k = dist.argmin(dim=-1)
        chosen = self.codebook[k]
        quantized = h + (chosen - h).detach()
        return quantized, k, chosen, dist

    def infer_codes(self, z_prev: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        h = self.idm(z_prev, z_next)
        return torch.cdist(h, self.codebook, p=2).square().argmin(dim=-1)

    def forward(self, states, roles, valid, z_prev, z_next):
        h = self.idm(z_prev, z_next)
        quantized, k, chosen, dist = self.quantize(h)
        pred = self.predictor(states, roles, valid, quantized)
        return pred, k, h, chosen


