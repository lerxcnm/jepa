from __future__ import annotations

import math

import torch
from torch import nn


class EppsPulley(nn.Module):
    """Univariate Epps-Pulley characteristic-function test statistic.

    The empirical characteristic function of a one-dimensional sample is
    compared with that of N(0, 1):

        phi_hat(t) = mean_i exp(i t x_i),      phi_0(t) = exp(-t^2 / 2)

        T = N * integral_0^t_max |phi_hat(t) - phi_0(t)|^2 exp(-t^2 / 2) dt

    The statistic is N times the Gaussian-weighted integral over [0, t_max].
    Symmetry of the characteristic-function difference doubles the half-line
    integral. The factor N follows the reference LeJEPA implementation.
    """

    def __init__(self, t_max: float = 3.0, n_points: int = 17, scale_by_n: bool = True):
        super().__init__()
        if n_points < 3:
            raise ValueError("n_points must be at least 3")
        self.scale_by_n = bool(scale_by_n)
        t = torch.linspace(0.0, t_max, n_points)
        dt = float(t[1] - t[0])
        weights = torch.full((n_points,), 2.0 * dt)
        weights[0] = weights[-1] = dt
        window = torch.exp(-0.5 * t**2)
        self.register_buffer("t", t)
        self.register_buffer("weight", weights * window)
        self.register_buffer("target", window)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [N]. Keep the sample axis as N; do not normalize it.
        x = x.reshape(-1)
        n = x.shape[0]
        phase = x[:, None] * self.t[None, :]
        phi_re = torch.cos(phase).mean(dim=0)
        phi_im = torch.sin(phase).mean(dim=0)
        diff2 = (phi_re - self.target) ** 2 + phi_im**2
        statistic = (diff2 * self.weight).sum()
        return statistic * n if self.scale_by_n else statistic

    def batch(self, x: torch.Tensor) -> torch.Tensor:
        """Statistic for several projected samples at once.

        x: [N, S]. Returns one scalar per slice, shape [S].
        """
        n = x.shape[0]
        phase = x[:, :, None] * self.t[None, None, :]
        phi_re = torch.cos(phase).mean(dim=0)
        phi_im = torch.sin(phase).mean(dim=0)
        diff2 = (phi_re - self.target[None, :]) ** 2 + phi_im**2
        statistic = (diff2 * self.weight[None, :]).sum(dim=1)
        return statistic * n if self.scale_by_n else statistic


class SIGReg(nn.Module):
    """Sketched Isotropic Gaussian Regularization.

    Draws fresh random unit directions on S^(d-1) each call, projects the batch
    embeddings onto those directions, and averages Epps-Pulley statistics.
    Directions are drawn on the sphere rather than from a Gaussian-normalized
    map; the projection scale is the embedding's own scale.
    """

    def __init__(
        self,
        num_slices: int = 256,
        t_max: float = 3.0,
        n_points: int = 17,
        scale_by_n: bool = True,
    ):
        super().__init__()
        self.num_slices = int(num_slices)
        self.scale_by_n = bool(scale_by_n)
        self.epps = EppsPulley(t_max=t_max, n_points=n_points, scale_by_n=scale_by_n)

    def forward(self, embeddings: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if embeddings.ndim != 2:
            raise ValueError(f"SIGReg expects [N, D] embeddings, got {tuple(embeddings.shape)}")
        n, d = embeddings.shape
        if n < 2:
            raise ValueError("SIGReg needs at least two samples")
        # Reparameterization-free unit vectors, fresh every forward call.
        device = embeddings.device
        if generator is not None and generator.device != device:
            generator = None
        dirs = torch.randn((self.num_slices, d), device=device, dtype=torch.float32, generator=generator)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        projected = torch.matmul(embeddings.float(), dirs.t())  # [N, S]
        return self.epps.batch(projected).mean()


def effective_rank(z: torch.Tensor, eps: float = 1e-12) -> float:
    """Participation ratio of the covariance spectrum: (sum lambda)^2 / sum lambda^2."""
    z = z.detach().float().reshape(-1, z.shape[-1])
    z = z - z.mean(dim=0, keepdim=True)
    cov = (z.t() @ z) / max(1, z.shape[0] - 1)
    eig = torch.linalg.eigvalsh(cov).clamp_min(eps)
    return float((eig.sum() ** 2 / (eig**2).sum()).item())


def rank_fraction(z: torch.Tensor) -> float:
    return effective_rank(z) / z.shape[-1]


def random_gaussian_reference(n: int, d: int, seed: int = 0) -> dict[str, float]:
    g = torch.Generator().manual_seed(seed)
    ref = torch.randn((n, d), generator=g)
    return {
        "rank_fraction": rank_fraction(ref),
        "mean_offdiag_cosine": mean_offdiag_cosine(ref),
        "std_per_dim_mean": float(ref.std(dim=0, unbiased=False).mean().item()),
    }


def mean_offdiag_cosine(z: torch.Tensor) -> float:
    z = z.detach().float().reshape(-1, z.shape[-1])
    z = z - z.mean(dim=0, keepdim=True)
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    if z.shape[0] > 2048:
        z = z[:2048]
    gram = z @ z.t()
    n = gram.shape[0]
    off = gram.sum() - gram.diagonal().sum()
    return float((off / (n * (n - 1))).item())


def geometry_report(z: torch.Tensor) -> dict[str, float]:
    d = z.shape[-1]
    flat = z.detach().float().reshape(-1, d)
    std = flat.std(dim=0, unbiased=False)
    ref = random_gaussian_reference(min(flat.shape[0], 2048), d)
    out = {
        "n": int(flat.shape[0]),
        "dim": int(d),
        "rank_fraction": rank_fraction(flat),
        "mean_offdiag_cosine": mean_offdiag_cosine(flat),
        "std_per_dim_mean": float(std.mean().item()),
        "std_per_dim_min": float(std.min().item()),
        "fraction_dead_dims_lt_0.05": float((std < 0.05).float().mean().item()),
        "gaussian_rank_fraction": ref["rank_fraction"],
        "gaussian_mean_offdiag_cosine": ref["mean_offdiag_cosine"],
    }
    return out
