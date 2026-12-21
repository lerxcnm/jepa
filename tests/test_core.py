from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.config import ModelConfig  # noqa: E402
from tiny_jepa.data import STYLE_TO_ID, DialogueData, pad_encoded  # noqa: E402
from tiny_jepa.model import Decoder, Encoder, Predictor, parameter_report  # noqa: E402
from tiny_jepa.semantics import detect_move, score_generation  # noqa: E402
from tiny_jepa.sigreg import SIGReg, effective_rank, rank_fraction  # noqa: E402
from tiny_jepa.train import multi_positive_infonce  # noqa: E402
from tiny_jepa.unsupervised_vq import code_health, nmi_and_purity  # noqa: E402
from tiny_jepa.tokenizer import WordTokenizer  # noqa: E402
from tiny_jepa.world import (  # noqa: E402
    KEEPSAKES,
    MOVE_TEMPLATES,
    MOVES,
    PLACES,
    generate_dataset,
    render_turn,
)


class SyntheticDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls.tmp.name)
        cls.meta = generate_dataset(cls.data_dir, train_roots=8, val_roots=2, test_roots=2, dialogue_views=3, seed=1)
        cls.tokenizer = WordTokenizer.load(cls.data_dir / "tokenizer.json")
        cls.nodes = [json.loads(line) for line in (cls.data_dir / "nodes.jsonl").read_text().splitlines()]
        cls.edges = [json.loads(line) for line in (cls.data_dir / "edges.jsonl").read_text().splitlines()]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.tmp.cleanup()

    def test_counts_and_counterfactual_branching(self) -> None:
        self.assertEqual(len(self.nodes), (8 + 2 + 2) * 6)
        self.assertEqual(len(self.edges), (8 + 2 + 2) * 5)
        per_context: dict[int, int] = {}
        for edge in self.edges:
            per_context[edge["context_id"]] = per_context.get(edge["context_id"], 0) + 1
        self.assertTrue(all(v == 5 for v in per_context.values()))
        self.assertEqual(self.meta["vocab_size"], len(self.tokenizer))

    def test_scene_pairs_are_disjoint_across_splits(self) -> None:
        seen: dict[str, set[tuple[str, str]]] = {"train": set(), "val": set(), "test": set()}
        for node in self.nodes:
            seen[node["split"]].add((node["place"], node["keepsake"]))
        self.assertFalse(seen["train"] & seen["val"])
        self.assertFalse(seen["train"] & seen["test"])
        self.assertFalse(seen["val"] & seen["test"])
        self.assertGreater(len(seen["train"]), 3)
        self.assertTrue(seen["train"] & {(p, k) for p in PLACES for k in KEEPSAKES})

    def test_views_are_multiple_renderings_not_duplicates(self) -> None:
        for node in self.nodes[:20]:
            self.assertEqual(len(node["views"]), 1 + 3)
            self.assertTrue(node["views"][0].startswith("state card"))
            turns = [d["turn"] for d in node["dialogue_views"]]
            self.assertGreaterEqual(len(set(turns)), 2)
            for turn in turns:
                self.assertTrue(turn.startswith(node["actor"] + ":"))

    def test_split_seed_changes_held_out_scene_pairs(self) -> None:
        from tiny_jepa.world import split_scene_pairs

        a = split_scene_pairs(2026)
        b = split_scene_pairs(2027)
        self.assertNotEqual(a["test"], b["test"])
        self.assertNotEqual(a["train"], b["train"])

    def test_tokenizer_has_no_oov_and_roundtrips(self) -> None:
        for node in self.nodes:
            joined = " ".join(node["views"])
            ids = self.tokenizer.encode_raw(joined)
            self.assertTrue(ids)
            self.assertTrue(self.tokenizer.decode(ids))

    def test_all_templates_semantically_parse(self) -> None:
        target = {
            "place": "harbor",
            "keepsake": "locket",
            "move": "ask",
        }
        for move, templates in MOVE_TEMPLATES.items():
            self.assertEqual(len(templates), 4)
            for tid in range(4):
                text, got_tid = render_turn("mira", "theo", move, "harbor", "locket", tid)
                self.assertEqual(got_tid, tid)
                self.assertEqual(detect_move(text), move)
                target["move"] = move
                self.assertTrue(score_generation(text, target)["joint"], text)

    def test_data_class_groups_five_actions(self) -> None:
        cfg = ModelConfig(vocab_size=0, d_model=32, n_heads=4, enc_layers=1, dec_layers=1, pred_layers=1, state_dim=16, pred_heads=2, ffn_mult=2, max_input_len=96, max_target_len=24)
        data = DialogueData(self.data_dir, cfg)
        self.assertEqual(cfg.vocab_size, len(self.tokenizer))
        self.assertTrue(all(len(g) == 5 for g in data.groups["train"]))
        self.assertEqual(data.num_styles, len(STYLE_TO_ID))
        self.assertEqual(data.num_views, 4)


class SIGRegTests(unittest.TestCase):
    def test_gaussian_has_lower_statistic_than_collapse(self) -> None:
        torch.manual_seed(0)
        sig = SIGReg(128)
        gaussian = torch.randn(512, 32)
        collapsed = torch.zeros(512, 32)
        anisotropic = gaussian.clone()
        anisotropic[:, 0] *= 20.0
        lg = sig(gaussian).item()
        lc = sig(collapsed).item()
        la = sig(anisotropic).item()
        self.assertLess(lg, 5.0)
        self.assertGreater(lc, 10 * lg)
        self.assertGreater(la, lg)

    def test_sigreg_gradient_exists_and_is_finite(self) -> None:
        torch.manual_seed(0)
        z = torch.randn(128, 16, requires_grad=True)
        loss = SIGReg(32)(z)
        loss.backward()
        self.assertIsNotNone(z.grad)
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum().item()), 0.0)

    def test_batch_scaling_and_optional_per_slice_statistic(self) -> None:
        torch.manual_seed(0)
        x = torch.randn(50, 8) * 1.7
        scaled = SIGReg(32, scale_by_n=True)(x).item()
        unscaled = SIGReg(32, scale_by_n=False)(x).item()
        self.assertGreater(scaled, 0.0)
        # Both calls draw fresh directions; tolerances reflect that Monte Carlo noise.
        self.assertGreater(scaled, 10.0 * unscaled)

    def test_effective_rank_separates_isotropic_and_rank_one(self) -> None:
        torch.manual_seed(0)
        g = torch.randn(2000, 32)
        rank1 = torch.randn(2000, 1).expand(2000, 32) + 1e-4 * torch.randn(2000, 32)
        self.assertGreater(rank_fraction(g), 0.7)
        self.assertLess(rank_fraction(rank1), 0.05)


class InfoNCETests(unittest.TestCase):
    def test_multi_positive_infonce_prefers_same_node_views(self) -> None:
        torch.manual_seed(0)
        base = torch.randn(8, 12)
        coherent = base[:, None, :].repeat(1, 4, 1) + 0.01 * torch.randn(8, 4, 12)
        labels = list(range(8))
        good = multi_positive_infonce(coherent, labels, temperature=0.1)
        flat = coherent.reshape(-1, 12)
        scrambled = flat[torch.randperm(flat.shape[0])].view(8, 4, 12)
        bad = multi_positive_infonce(scrambled, labels, temperature=0.1)
        self.assertLess(float(good), float(bad))
        self.assertGreater(float(bad), 1.0)

    def test_multi_positive_infonce_has_finite_gradients(self) -> None:
        torch.manual_seed(0)
        z = torch.randn(4, 3, 8, requires_grad=True)
        loss = multi_positive_infonce(z, [10, 11, 12, 13], temperature=0.1)
        loss.backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0.0)


class UnsupervisedVQTests(unittest.TestCase):
    def test_code_health_detects_collapse_and_balance(self) -> None:
        balanced = code_health(torch.arange(8).repeat_interleave(4), 8)
        collapsed = code_health(torch.zeros(32, dtype=torch.long), 8)
        self.assertEqual(balanced["active_codes"], 8)
        self.assertAlmostEqual(balanced["perplexity"], 8.0, places=5)
        self.assertEqual(collapsed["active_codes"], 1)
        self.assertAlmostEqual(collapsed["perplexity"], 1.0, places=5)

    def test_nmi_and_purity_perfect_and_independent(self) -> None:
        labels = torch.arange(5).repeat_interleave(10)
        codes = labels.clone()
        perfect = nmi_and_purity(codes, labels, 8, 5)
        self.assertAlmostEqual(perfect["nmi"], 1.0, places=6)
        self.assertAlmostEqual(perfect["purity"], 1.0, places=6)
        independent = nmi_and_purity(labels % 5, torch.arange(50) % 2, 5, 2)
        self.assertLess(independent["nmi"], 1e-6)


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(0)
        cls.cfg = ModelConfig(
            vocab_size=100, d_model=64, n_heads=4, enc_layers=2, dec_layers=2,
            pred_layers=2, state_dim=32, pred_heads=4, ffn_mult=2,
            memory_tokens=4, max_input_len=48, max_target_len=12,
        )
        cls.encoder = Encoder(cls.cfg).eval()
        cls.predictor = Predictor(cls.cfg).eval()
        cls.decoder = Decoder(cls.cfg, num_styles=6).eval()

    def test_encoder_returns_last_valid_state(self) -> None:
        ids = torch.tensor([[1, 5, 6, 2, 0, 0], [1, 7, 8, 9, 2, 0]])
        valid = ids != 0
        z = self.encoder(ids, valid)
        self.assertEqual(tuple(z.shape), (2, 32))
        # Changing padding tokens must not change the pooled state.
        ids2 = ids.clone()
        ids2[0, 4:] = 77
        z2 = self.encoder(ids2, valid)
        self.assertTrue(torch.allclose(z, z2, atol=1e-6))

    def test_predictor_and_decoder_shapes_and_loss(self) -> None:
        z_h = torch.randn(3, 32)
        z_a = torch.randn(3, 32)
        pred = self.predictor(z_h, z_a)
        self.assertEqual(tuple(pred.shape), (3, 32))
        inp = torch.tensor([[1, 5, 6], [1, 7, 8], [1, 9, 2]])
        labels = torch.tensor([[5, 6, 2], [7, 8, 2], [9, 2, 0]])
        style = torch.tensor([0, 1, 2])
        logits = self.decoder(inp, inp != 0, pred.detach(), style)
        self.assertEqual(tuple(logits.shape), (3, 3, 100))
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 100), labels.reshape(-1), ignore_index=0)
        self.assertTrue(torch.isfinite(loss))

    def test_decoder_is_causal(self) -> None:
        z = torch.randn(1, 32)
        style = torch.tensor([0])
        a = torch.tensor([[1, 5, 6, 7]])
        b = a.clone()
        b[0, 3] = 9  # future token
        valid = torch.ones_like(a, dtype=torch.bool)
        with torch.no_grad():
            la = self.decoder(a, valid, z, style)
            lb = self.decoder(b, valid, z, style)
        self.assertTrue(torch.allclose(la[:, :3], lb[:, :3], atol=1e-6))
        self.assertFalse(torch.allclose(la[:, 3], lb[:, 3]))

    def test_projector_layernorm_has_no_train_eval_drift(self) -> None:
        ids = torch.tensor([[1, 5, 6, 2, 0], [1, 7, 8, 9, 2]])
        valid = ids != 0
        self.assertIsInstance(self.encoder.projector.norm1, nn.LayerNorm)
        self.assertIsInstance(self.encoder.projector.out_norm, nn.LayerNorm)
        self.assertFalse(self.encoder.projector.out_norm.elementwise_affine)
        self.assertFalse(any(isinstance(m, nn.BatchNorm1d) for m in self.encoder.projector.modules()))
        self.encoder.eval()
        with torch.no_grad():
            h, z_eval = self.encoder.forward_features(ids, valid)
            self.encoder.projector.train()
            z_train = self.encoder.projector(h)
            self.encoder.projector.eval()
            z_batch_api = self.encoder.projector(h, batch_stats=True)
        self.assertTrue(torch.allclose(z_eval, z_train, atol=1e-6))
        self.assertTrue(torch.equal(z_eval, z_batch_api))
        self.assertEqual(tuple(h.shape), (2, 64))
        self.assertEqual(tuple(z_eval.shape), (2, 32))
        # Per-sample LayerNorm(affine=False): each vector has unit variance.
        self.assertTrue(torch.allclose(z_eval.var(dim=-1, unbiased=False), torch.ones(2), atol=5e-3))
        self.assertTrue(torch.allclose(z_eval.mean(dim=-1), torch.zeros(2), atol=1e-5))

    def test_greedy_generate_has_requested_shape(self) -> None:
        z = torch.randn(2, 32)
        style = torch.tensor([0, 1])
        rows = self.decoder.generate(z, style, bos_id=1, eos_id=2, max_new_tokens=5, greedy=True)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(len(r) <= 5 for r in rows))

    def test_default_parameter_budget_is_under_150m(self) -> None:
        default = ModelConfig(vocab_size=32768)
        report = parameter_report(default, num_styles=6)
        self.assertLess(report["total"], 150_000_000)
        self.assertEqual(report["total"], sum(report[k] for k in ("encoder", "predictor", "decoder")))
        # The synthetic word-level vocab makes the actual run smaller still.
        self.assertLess(parameter_report(self.cfg, 6)["total"], 2_000_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
