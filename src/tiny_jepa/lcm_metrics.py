"""Pure-Python sentence reconstruction metrics (BLEU, ROUGE-L, noun retention)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import torch
import torch.nn.functional as F

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "while", "of", "to", "in", "on", "at",
    "by", "for", "with", "about", "against", "between", "into", "through", "during",
    "before", "after", "above", "below", "from", "up", "down", "out", "off", "over",
    "under", "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "any", "both", "each", "few", "more", "most", "other", "some",
    "such", "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "can", "will", "just", "don", "should", "now", "is", "are", "was", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "would", "could",
    "might", "must", "shall", "may", "i", "me", "my", "myself", "we", "our", "ours",
    "you", "your", "yours", "he", "him", "his", "she", "her", "hers", "it", "its",
    "they", "them", "their", "theirs", "this", "that", "these", "those", "as", "at",
    "but", "by", "for", "from", "in", "into", "of", "on", "or", "so", "to", "with",
}


def words(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def ngrams(tokens: list[str], n: int) -> Counter:
    return Counter(tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1)))


def corpus_bleu(hyps: list[str], refs: list[str], max_n: int = 4) -> dict[str, float]:
    clipped = [0] * max_n
    total = [0] * max_n
    hyp_len = ref_len = 0
    for h, r in zip(hyps, refs):
        ht, rt = words(h), words(r)
        hyp_len += len(ht)
        ref_len += len(rt)
        for n in range(1, max_n + 1):
            hc, rc = ngrams(ht, n), ngrams(rt, n)
            clipped[n - 1] += sum(min(v, rc[k]) for k, v in hc.items())
            total[n - 1] += sum(hc.values())
    if hyp_len == 0:
        return {"bleu": 0.0, **{f"bleu{n}": 0.0 for n in range(1, max_n + 1)}}
    logp = 0.0
    bns = {}
    for n in range(1, max_n + 1):
        p = clipped[n - 1] / max(1, total[n - 1])
        # Small positive floor avoids -inf when no 4-gram survives in a tiny corpus;
        # with 2500-3000 sentences corpus matches are plentiful.
        p = max(p, 1e-12)
        bns[f"bleu{n}"] = p
        logp += math.log(p) / max_n
    bp = 1.0 if hyp_len > ref_len else math.exp(1.0 - ref_len / max(1, hyp_len))
    bleu = bp * math.exp(logp)
    return {"bleu": bleu, **bns}


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def mean_rouge_l(hyps: list[str], refs: list[str]) -> dict[str, float]:
    f1s = []
    for h, r in zip(hyps, refs):
        ht, rt = words(h), words(r)
        lcs = _lcs_length(ht, rt)
        if lcs == 0:
            f1s.append(0.0)
            continue
        p, rec = lcs / max(1, len(ht)), lcs / max(1, len(rt))
        f1s.append(2 * p * rec / (p + rec))
    return {"rouge_l_f1": sum(f1s) / max(1, len(f1s))}


def semantic_cosines(orig: list[str], recon: list[str], tok, backbone, device: torch.device,
                     batch_size: int = 128) -> dict[str, float]:
    @torch.no_grad()
    def encode(texts: list[str]) -> torch.Tensor:
        out = []
        for s in range(0, len(texts), batch_size):
            chunk = texts[s : s + batch_size]
            enc = tok(chunk, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            hs = backbone(**enc).last_hidden_state.float()
            m = enc["attention_mask"].float().unsqueeze(-1)
            pooled = (hs * m).sum(1) / m.sum(1).clamp_min(1.0)
            out.append(F.normalize(pooled, dim=-1).cpu())
        return torch.cat(out)
    a = encode(orig)
    b = encode(recon)
    cos = F.cosine_similarity(a, b, dim=-1)
    return {"semantic_cosine_mean": float(cos.mean()), "semantic_cosine_median": float(cos.median())}


def noun_preservation(hyps: list[str], refs: list[str]) -> dict[str, float]:
    """Recall of original reference words/nouns in reconstructed hypotheses."""
    content_recall = []
    unigram_recall = []
    exact = []
    keyword_groups = {
        "nerd": ("nerd", "nerds", "nerdy"),
        "glasses": ("glasses", "glass", "eyeglasses", "spectacles"),
        "bully": ("bully", "bullies", "bullied", "bullying"),
    }
    kw_total = {k: 0 for k in keyword_groups}
    kw_kept = {k: 0 for k in keyword_groups}
    proper_total = proper_kept = 0
    for h, r in zip(hyps, refs):
        rec_words = words(h)
        rec_set = set(rec_words)
        orig_words = words(r)
        unigram_recall.append(len([w for w in orig_words if w in rec_set]) / max(1, len(orig_words)))
        c = [w for w in orig_words if len(w) >= 3 and w not in STOPWORDS]
        content_recall.append(len([w for w in c if w in rec_set]) / max(1, len(c)))
        exact.append(float(" ".join(rec_words) == " ".join(orig_words)))
        for k, forms in keyword_groups.items():
            if any(f in orig_words for f in forms):
                kw_total[k] += 1
                kw_kept[k] += int(any(f in rec_set for f in forms))
        raw_words = re.findall(r"[A-Za-z][A-Za-z'\-]+", r)
        for i, w in enumerate(raw_words):
            if i > 0 and w[0].isupper() and w.lower() not in STOPWORDS:
                proper_total += 1
                proper_kept += int(w.lower() in rec_set)
    out = {
        "content_word_recall": sum(content_recall) / max(1, len(content_recall)),
        "unigram_recall": sum(unigram_recall) / max(1, len(unigram_recall)),
        "exact_match": sum(exact) / max(1, len(exact)),
        "proper_noun_recall": proper_kept / max(1, proper_total),
        "proper_noun_count": proper_total,
    }
    for k in keyword_groups:
        out[f"keyword_{k}_count"] = kw_total[k]
        out[f"keyword_{k}_recall"] = kw_kept[k] / max(1, kw_total[k])
    return out


def summarize_reconstruction(hyps: list[str], refs: list[str], tok, backbone, device) -> dict:
    out = {}
    out.update(corpus_bleu(hyps, refs))
    out.update(mean_rouge_l(hyps, refs))
    out.update(semantic_cosines(refs, hyps, tok, backbone, device))
    out.update(noun_preservation(hyps, refs))
    return out
