from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.real_planner_common import (  # noqa: E402
    LoRALinear,
    batch_histories,
    batch_planner,
    history_ids,
    history_mean_latents,
    target_ids,
)
from tiny_jepa.real_planner_eval import centered_cosine, resolve_checkpoint  # noqa: E402


class _Enc:
    def __init__(self, ids):
        self.input_ids = ids


class _CharTok:
    """Deterministic character tokenizer for unit tests (no model download)."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return _Enc([ord(c) + 1 for c in text])


class PlannerHelperTests(unittest.TestCase):
    def test_history_ids_keeps_recent_turns_and_assistant_marker(self):
        tok = _CharTok()
        history = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"TURN{i}"} for i in range(6)]
        rec = {"system": "", "history": history}
        ids = history_ids(rec, tok, max_tokens=1000, max_turns=4)
        text = "".join(chr(i - 1) for i in ids)
        self.assertIn("TURN2", text)
        self.assertIn("TURN5", text)
        self.assertNotIn("TURN1", text)
        self.assertNotIn("TURN0", text)
        self.assertTrue(text.endswith("Assistant:"))

    def test_history_ids_truncation_preserves_system_and_recent_tail(self):
        tok = _CharTok()
        rec = {
            "system": "SYSTEM_PROMPT_LONG_TEXT",
            "history": [{"role": "user", "text": "u" * 40}, {"role": "assistant", "text": "a" * 40}],
        }
        ids = history_ids(rec, tok, max_tokens=60, max_turns=4)
        self.assertEqual(len(ids), 60)
        text = "".join(chr(i - 1) for i in ids)
        self.assertTrue(text.startswith("System: SYSTEM_PROMPT_LONG_TEXT"))  # 48-char cap not reached
        self.assertTrue(text.endswith("Assistant:"))

    def test_target_ids_caps_and_appends_eos(self):
        tok = _CharTok()
        ids = target_ids({"target": "abcdefghij"}, tok, max_tokens=5)
        self.assertEqual(ids[-1], tok.eos_token_id)
        self.assertEqual(len(ids), 5)
        self.assertEqual(ids[:4], [ord(c) + 1 for c in "abcd"])

    def test_history_mean_ignores_left_padding(self):
        h = torch.tensor([[[0.0, 0.0], [1.0, 3.0], [3.0, 5.0]], [[5.0, 9.0], [2.0, 6.0], [1.0, 1.0]]])
        valid = torch.tensor([[False, True, True], [True, True, False]])
        mean = history_mean_latents(h, valid)
        self.assertTrue(torch.allclose(mean[0], torch.tensor([2.0, 4.0])))
        self.assertTrue(torch.allclose(mean[1], torch.tensor([3.5, 7.5])))

    def test_batch_histories_left_pads_and_masks(self):
        h, m = batch_histories([[1, 2, 3], [4]], pad_id=0, device=torch.device("cpu"))
        self.assertEqual(h.tolist(), [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(m.tolist(), [[1, 1, 1], [0, 0, 1]])

    def test_batch_planner_shapes_and_target_masking(self):
        hi, hm, ti, tl, tm = batch_planner(
            [[1, 2, 3], [4]], [[5, 6], [7]], pad_id=0, device=torch.device("cpu"),
        )
        self.assertEqual(tuple(hi.shape), (2, 3))
        self.assertEqual(tuple(ti.shape), (2, 2))
        self.assertEqual(ti.tolist(), [[5, 6], [7, 0]])
        self.assertEqual(tl.tolist(), [[5, 6], [7, -100]])
        self.assertEqual(tm.tolist(), [[1, 1], [1, 0]])

    def test_lora_linear_zero_init_matches_base_and_only_adapters_train(self):
        torch.manual_seed(0)
        base = nn.Linear(4, 3)
        lora = LoRALinear(base, r=2, alpha=4)
        x = torch.randn(5, 4)
        self.assertTrue(torch.allclose(lora(x), base(x), atol=1e-6))
        self.assertTrue(torch.allclose(lora.B, torch.zeros_like(lora.B)))
        self.assertTrue(lora.A.requires_grad and lora.B.requires_grad)
        self.assertFalse(lora.base.weight.requires_grad)
        with torch.no_grad():
            lora.B.fill_(0.1)
        out = lora(x)
        self.assertFalse(torch.allclose(out, base(x)))
        out.sum().backward()
        self.assertIsNotNone(lora.A.grad)
        self.assertIsNotNone(lora.B.grad)
        self.assertIsNone(lora.base.weight.grad)

    def test_centered_cosine_subtracts_mean_before_normalizing(self):
        emb = torch.tensor([[1.0, 0.0]])
        tgt = torch.tensor([[0.0, 1.0]])
        uncentered = torch.nn.functional.cosine_similarity(emb, tgt, dim=-1)
        centered = centered_cosine(emb, tgt, mu=torch.tensor([[0.5, 0.5]]))
        self.assertAlmostEqual(float(uncentered), 0.0, places=6)
        self.assertAlmostEqual(float(centered), -1.0, places=6)

    def test_resolve_checkpoint_precedence(self):
        with tempfile.TemporaryDirectory() as d:
            run = Path(d)
            (run / "planner_phase1_best.pt").write_bytes(b"p1")
            self.assertEqual(resolve_checkpoint(run).name, "planner_phase1_best.pt")
            (run / "planner_phase2_best.pt").write_bytes(b"p2")
            self.assertEqual(resolve_checkpoint(run).name, "planner_phase2_best.pt")
            (run / "planner_decoder.pt").write_bytes(b"dec")
            self.assertEqual(resolve_checkpoint(run).name, "planner_decoder.pt")
            self.assertEqual(resolve_checkpoint(run, "/tmp/override.pt"), Path("/tmp/override.pt"))


if __name__ == "__main__":
    unittest.main()
