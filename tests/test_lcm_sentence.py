from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tiny_jepa.lcm_data import split_sentences  # noqa: E402
from tiny_jepa.lcm_metrics import corpus_bleu, mean_rouge_l, noun_preservation  # noqa: E402


class LcmSentenceTests(unittest.TestCase):
    def test_split_sentences_filters_by_word_count_and_splits_punctuation(self):
        text = "Hi there. The nerd wears thick glasses and argues with the bully! A very short one. " \
               "This is another valid sentence with several specific nouns."
        sents = split_sentences(text)
        self.assertEqual(len(sents), 2)
        self.assertIn("The nerd wears thick glasses and argues with the bully!", sents)
        self.assertIn("This is another valid sentence with several specific nouns.", sents)

    def test_bleu_and_rouge_identical_inputs_are_perfect(self):
        ref = ["The nerd wears thick glasses and argues with the bully."]
        bleu = corpus_bleu(ref, ref)
        self.assertAlmostEqual(bleu["bleu"], 1.0, places=6)
        self.assertAlmostEqual(mean_rouge_l(ref, ref)["rouge_l_f1"], 1.0, places=6)

    def test_noun_preservation_counts_keywords_and_proper_names(self):
        refs = ["The nerd wears glasses and fights the bully Tanya."]
        hyps = ["The nerd wears glasses and fights the bully Tanya."]
        m = noun_preservation(hyps, refs)
        self.assertEqual(m["keyword_nerd_recall"], 1.0)
        self.assertEqual(m["keyword_glasses_recall"], 1.0)
        self.assertEqual(m["keyword_bully_recall"], 1.0)
        self.assertEqual(m["proper_noun_recall"], 1.0)
        bad = noun_preservation(["The student wears nothing and fights someone Bob."], refs)
        self.assertEqual(bad["keyword_nerd_recall"], 0.0)
        self.assertEqual(bad["keyword_glasses_recall"], 0.0)
        self.assertEqual(bad["keyword_bully_recall"], 0.0)
        self.assertEqual(bad["proper_noun_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
