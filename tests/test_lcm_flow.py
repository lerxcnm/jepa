from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.lcm_flow import LatentFlowModel  # noqa: E402


class LcmFlowTests(unittest.TestCase):
    def _model(self):
        torch.manual_seed(0)
        return LatentFlowModel(
            latent_dim=16, history=8, d_model=32, ctx_layers=1, vel_layers=1,
            n_heads=2, ff_mult=2, time_dim=16, dropout=0.0, cfg_dropout=0.1,
        )

    def test_flow_loss_and_cfg_dropout_backprop(self):
        m = self._model()
        b, h, d = 4, 8, 16
        hl = torch.randn(b, h, d)
        hv = torch.ones(b, h, dtype=torch.bool)
        hv[0, :3] = False
        hr = torch.randint(0, 2, (b, h))
        z1 = torch.randn(b, d)
        eps = torch.randn(b, d)
        tau = torch.rand(b)
        loss = m.flow_loss(hl, hv, hr, z1, eps=eps, tau=tau, drop_context=torch.tensor([True, False, True, False]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(m.velocity.null_context.grad is not None)
        self.assertTrue(any(q.grad is not None for q in m.context_encoder.parameters()))

    def test_cfg_sampling_shapes_and_shift_at_boundaries(self):
        m = self._model().eval()
        b, h, d = 3, 8, 16
        hl = torch.randn(b, h, d)
        hv = torch.ones(b, h, dtype=torch.bool)
        hv[0, :2] = False
        hr = torch.randint(0, 2, (b, h))
        with torch.no_grad():
            z1 = m.sample(hl, hv, hr, cfg_scale=1.0, steps=4, solver="euler", seed=7, batch_size=2)
            z1b = m.sample(hl, hv, hr, cfg_scale=1.0, steps=4, solver="euler", seed=7, batch_size=2)
            z2 = m.sample(hl, hv, hr, cfg_scale=1.5, steps=4, solver="heun", seed=7, batch_size=2)
            zu = m.sample(hl, hv, hr, cfg_scale=1.0, steps=4, solver="euler", seed=7, batch_size=2, unconditional=True)
        self.assertEqual(tuple(z1.shape), (b, d))
        self.assertTrue(torch.allclose(z1, z1b, atol=1e-6))
        self.assertEqual(tuple(z2.shape), (b, d))
        self.assertEqual(tuple(zu.shape), (b, d))
        self.assertTrue(torch.isfinite(z2).all())
        # CFG guidance differs from conditional-only sampling.
        self.assertFalse(torch.allclose(z1, z2, atol=1e-6))
        # Unconditional ignores history content.
        hl2 = torch.randn_like(hl)
        zu2 = m.sample(hl2, hv, hr, cfg_scale=1.0, steps=4, solver="euler", seed=7, batch_size=2, unconditional=True)
        self.assertTrue(torch.allclose(zu, zu2, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
