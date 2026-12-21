from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.config import ModelConfig  # noqa: E402
from tiny_jepa.real_data import RealTokenizer  # noqa: E402
from tiny_jepa.real_model import RealHistoryPredictor, RealPolicy, RealVQModel  # noqa: E402


@unittest.skipUnless((ROOT / "data/real/tokenizer.json").exists(), "real tokenizer not prepared")
class RealCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = RealTokenizer.load(ROOT / "data/real/tokenizer.json")
        cls.cfg = ModelConfig(
            vocab_size=len(cls.tok), d_model=64, n_heads=4, enc_layers=1, dec_layers=1,
            pred_layers=2, state_dim=16, pred_heads=4, ffn_mult=2, memory_tokens=4,
            max_input_len=128, max_target_len=32, grad_checkpoint=False, projector_l2_normalize=True,
        )

    def test_real_tokenizer_encode_conditioned_and_decode(self):
        ids = self.tok.encode_conditioned("System text.", "Hello world.", 64)
        self.assertEqual(ids[-1], self.tok.state_id)
        self.assertEqual(ids[0], self.tok.bos_id)
        self.assertIn(self.tok.system_id, ids)
        self.assertIn(self.tok.turn_id, ids)
        target = self.tok.encode_decoder_target("A response.", 32)
        self.assertEqual(target[0], self.tok.bos_id)
        self.assertEqual(target[-1], self.tok.eos_id)
        self.assertEqual(self.tok.decode(target), "A response.")

    def test_history_predictor_policy_and_vq_forward_backward(self):
        torch.manual_seed(0)
        b, h, d = 3, 4, 16
        states = torch.randn(b, h, d)
        roles = torch.tensor([[0, 1, 0, 1]] * b)
        valid = torch.ones(b, h, dtype=torch.bool)
        valid[0, :2] = False
        code = torch.randn(b, d)
        pred_model = RealHistoryPredictor(self.cfg, max_history=h, d_model=32)
        out = pred_model(states, roles, valid, code)
        self.assertEqual(tuple(out.shape), (b, d))
        self.assertTrue(torch.isfinite(out).all())

        policy = RealPolicy(self.cfg, num_codes=8, max_history=h, d_model=32, n_layers=2)
        logits = policy(states, roles, valid)
        self.assertEqual(tuple(logits.shape), (b, 8))
        self.assertTrue(torch.isfinite(logits).all())

        vq = RealVQModel(self.cfg, num_codes=8, max_history=h, predictor_dim=32)
        z_prev, z_next = torch.randn(b, d), torch.randn(b, d)
        pred, k, hb, chosen = vq(states, roles, valid, z_prev, z_next)
        self.assertEqual(tuple(pred.shape), (b, d))
        self.assertTrue(bool(((k >= 0) & (k < 8)).all()))
        loss = pred.square().mean() + hb.square().mean() + chosen.square().mean()
        loss.backward()
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in vq.predictor.parameters()))
        self.assertTrue(any(p.grad is not None and torch.isfinite(p.grad).all() for p in vq.idm.parameters()))


if __name__ == "__main__":
    unittest.main()
