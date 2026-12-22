"""Compact reconstructive sentence autoencoder: T5-small encoder -> 4x128 slots -> T5-small decoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from transformers.modeling_outputs import BaseModelOutput

T5_NAME = "google-t5/t5-small"


def load_t5_tokenizer():
    tok = AutoTokenizer.from_pretrained(T5_NAME)
    return tok


class SentenceAutoencoder(nn.Module):
    def __init__(self, n_slots: int = 4, slot_dim: int = 128, max_length: int = 48):
        super().__init__()
        self.t5 = AutoModelForSeq2SeqLM.from_pretrained(T5_NAME)
        self.hidden = int(self.t5.config.d_model)
        self.n_slots = int(n_slots)
        self.slot_dim = int(slot_dim)
        self.latent_dim = self.n_slots * self.slot_dim
        self.max_length = int(max_length)
        self.enc_kv = nn.Linear(self.hidden, self.slot_dim)
        self.queries = nn.Parameter(torch.randn(self.n_slots, self.slot_dim) * 0.02)
        self.attn = nn.MultiheadAttention(
            embed_dim=self.slot_dim, num_heads=4, batch_first=True,
        )
        self.slot_norm1 = nn.LayerNorm(self.slot_dim)
        self.slot_ff = nn.Sequential(
            nn.Linear(self.slot_dim, 256), nn.GELU(), nn.Linear(256, self.slot_dim),
        )
        self.slot_norm2 = nn.LayerNorm(self.slot_dim)
        self.slot_to_mem = nn.Linear(self.slot_dim, self.hidden)

    def encode_ids(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        enc = self.t5.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        kv = self.enc_kv(enc)
        q = self.queries.unsqueeze(0).expand(enc.shape[0], -1, -1)
        key_pad = attention_mask == 0
        attn_out, _ = self.attn(q, kv, kv, key_padding_mask=key_pad, need_weights=False)
        x = self.slot_norm1(q + attn_out)
        x = x + self.slot_ff(x)
        slots = self.slot_norm2(x)
        z = slots.reshape(slots.shape[0], -1)
        mem = self.slot_to_mem(slots)
        return z, slots, mem

    def encode_texts(self, tok, texts: list[str], device: torch.device, batch_size: int = 128) -> torch.Tensor:
        was = self.training
        self.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(texts), batch_size):
                enc = tok(texts[s : s + batch_size], padding=True, truncation=True,
                          max_length=self.max_length, return_tensors="pt").to(device)
                z, _, _ = self.encode_ids(enc["input_ids"], enc["attention_mask"])
                out.append(z.float().cpu())
        if was:
            self.train()
        return torch.cat(out) if out else torch.empty((0, self.latent_dim))

    def latent_memory(self, z: torch.Tensor) -> torch.Tensor:
        slots = z.float().reshape(z.shape[0], self.n_slots, self.slot_dim)
        return self.slot_to_mem(slots)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor):
        _, _, mem = self.encode_ids(input_ids, attention_mask)
        mem_mask = torch.ones(mem.shape[:2], dtype=torch.long, device=mem.device)
        out = self.t5(
            encoder_outputs=BaseModelOutput(last_hidden_state=mem),
            attention_mask=mem_mask,
            labels=labels,
        )
        return out.loss, out.logits

    @torch.no_grad()
    def decode_latent(self, z: torch.Tensor, tok, max_new_tokens: int = 40,
                      num_beams: int = 4, batch_size: int = 64, device: torch.device | None = None,
                      no_repeat_ngram_size: int = 0, repetition_penalty: float = 1.0) -> list[str]:
        was = self.training
        self.eval()
        if device is None:
            device = next(self.parameters()).device
        outs: list[str] = []
        for s in range(0, z.shape[0], batch_size):
            zb = z[s : s + batch_size].float().to(device)
            mem = self.latent_memory(zb)
            mem_mask = torch.ones(mem.shape[:2], dtype=torch.long, device=device)
            kw = {}
            if no_repeat_ngram_size and no_repeat_ngram_size > 0:
                kw["no_repeat_ngram_size"] = int(no_repeat_ngram_size)
            if repetition_penalty and repetition_penalty != 1.0:
                kw["repetition_penalty"] = float(repetition_penalty)
            gen = self.t5.generate(
                encoder_outputs=BaseModelOutput(last_hidden_state=mem),
                attention_mask=mem_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                do_sample=False,
                decoder_start_token_id=self.t5.config.decoder_start_token_id,
                pad_token_id=tok.pad_token_id,
                eos_token_id=tok.eos_token_id,
                **kw,
            )
            outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
        if was:
            self.train()
        return outs

    @torch.no_grad()
    def reconstruct_texts(self, tok, texts: list[str], device: torch.device | None = None,
                          max_new_tokens: int = 40, num_beams: int = 4, batch_size: int = 64,
                          no_repeat_ngram_size: int = 0, repetition_penalty: float = 1.0) -> list[str]:
        if device is None:
            device = next(self.parameters()).device
        z = self.encode_texts(tok, texts, device, batch_size=batch_size).to(device)
        return self.decode_latent(z, tok, max_new_tokens=max_new_tokens, num_beams=num_beams,
                                  batch_size=batch_size, device=device,
                                  no_repeat_ngram_size=no_repeat_ngram_size,
                                  repetition_penalty=repetition_penalty)


def save_ae(path: str | Path, model: SentenceAutoencoder, config: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "config": {
            "n_slots": model.n_slots, "slot_dim": model.slot_dim,
            "latent_dim": model.latent_dim, "max_length": model.max_length,
            **config,
        },
    }, path)


def load_ae(path: str | Path, device: torch.device) -> tuple[SentenceAutoencoder, dict[str, Any]]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    model = SentenceAutoencoder(
        n_slots=int(cfg.get("n_slots", 4)), slot_dim=int(cfg.get("slot_dim", 128)),
        max_length=int(cfg.get("max_length", 48)),
    )
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck
