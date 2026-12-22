from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.llm_jepa_common import (  # noqa: E402
    LoRALinear,
    batch_planner,
    history_ids,
    target_ids,
    target_selected_loss,
    target_view_ids,
)


class _Enc:
    def __init__(self, ids):
        self.input_ids = ids


class _CharTok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return _Enc([ord(c) + 1 for c in text])


class LLMJepaTests(unittest.TestCase):
    def test_history_target_and_view_ids(self):
        tok = _CharTok()
        rec = {"system": "", "history": [{"role": "user", "text": f"TURN{i}"} for i in range(6)],
               "target": "hello target", "views": ["orig text", "de back", "fr back"]}
        ids = history_ids(rec, tok, max_tokens=200, max_turns=4)
        text = "".join(chr(i - 1) for i in ids)
        self.assertNotIn("TURN0", text)
        self.assertNotIn("TURN1", text)
        self.assertIn("TURN5", text)
        self.assertTrue(text.endswith("Assistant:"))
        tids = target_ids("hello target", tok, max_tokens=6)
        self.assertEqual(tids[-1], tok.eos_token_id)
        self.assertEqual(len(tids), 6)
        v = target_view_ids(rec, tok, 2, max_tokens=10)
        self.assertTrue("".join(chr(i - 1) for i in v[:-1]).startswith("fr back"))

    def test_lora_zero_init_and_gradient(self):
        torch.manual_seed(0)
        base = nn.Linear(4, 3)
        lora = LoRALinear(base, r=2, alpha=4)
        x = torch.randn(5, 4)
        self.assertTrue(torch.allclose(lora(x), base(x), atol=1e-6))
        self.assertFalse(lora.base.weight.requires_grad)
        self.assertTrue(lora.A.requires_grad and lora.B.requires_grad)
        with torch.no_grad():
            lora.B.fill_(0.1)
        lora(x).sum().backward()
        self.assertIsNotNone(lora.A.grad)
        self.assertIsNotNone(lora.B.grad)

    def test_target_selected_loss_matches_hf_loss(self):
        from transformers import LlamaConfig, LlamaForCausalLM

        torch.manual_seed(0)
        cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=64,
        )
        model = LlamaForCausalLM(cfg).eval()
        # batch 2: left-padded history + right-padded target
        hist = [[5, 6, 7], [0, 8, 9]]
        tgt = [[10, 11, 12], [13, 14, 0]]
        pad = 0
        b = 2
        hi = torch.tensor(hist)
        hmask = (hi != pad).long()
        ti = torch.tensor(tgt)
        tlabel = ti.clone()
        tlabel[tlabel == pad] = -100
        loss_sel = target_selected_loss(model, hi, hmask, ti, tlabel)
        # Equivalent full HF loss with labels masked for history/pads.
        inputs = torch.cat([hi, ti], dim=1)
        attn = torch.cat([hmask, (ti != pad).long()], dim=1)
        labels = torch.cat([torch.full_like(hi, -100), tlabel], dim=1)
        loss_hf = model(input_ids=inputs, attention_mask=attn, labels=labels).loss
        self.assertTrue(torch.allclose(loss_sel, loss_hf, atol=1e-5), (loss_sel.item(), loss_hf.item()))

    def test_batch_planner_left_pads_history(self):
        hi, hm, ti, tl, tm = batch_planner([[1, 2, 3], [4]], [[5], [6, 7]], pad_id=0, device=torch.device("cpu"))
        self.assertEqual(hi.tolist(), [[1, 2, 3], [0, 0, 4]])
        self.assertEqual(tl.tolist(), [[5, -100], [6, 7]])


if __name__ == "__main__":
    unittest.main()
