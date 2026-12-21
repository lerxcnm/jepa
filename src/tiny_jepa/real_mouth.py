"""SmolLM2-135M decoupled 'mouth' conditioned on 8 soft prefix tokens from z."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .data import cosine_schedule_with_warmup
from .real_data import read_jsonl

LLM_NAME = "HuggingFaceTB/SmolLM2-135M"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class PrefixProjector(nn.Module):
    def __init__(self, state_dim: int, n_prefix: int, hidden_size: int, inner: int = 512):
        super().__init__()
        self.n_prefix = n_prefix
        self.hidden_size = hidden_size
        self.net = nn.Sequential(
            nn.Linear(state_dim, inner), nn.GELU(), nn.Linear(inner, n_prefix * hidden_size),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).view(z.shape[0], self.n_prefix, self.hidden_size)


class SmolMouth(nn.Module):
    def __init__(self, state_dim: int = 128, n_prefix: int = 8, model_name: str = LLM_NAME):
        super().__init__()
        from transformers import AutoModelForCausalLM

        self.llm = AutoModelForCausalLM.from_pretrained(model_name)
        self.llm.config.use_cache = False
        self.hidden = int(self.llm.config.hidden_size)
        self.n_prefix = n_prefix
        self.projector = PrefixProjector(state_dim, n_prefix, self.hidden)

    def prefix(self, z: torch.Tensor) -> torch.Tensor:
        dtype = next(self.projector.parameters()).dtype
        return self.projector(z.to(dtype=dtype))

    def forward(self, z: torch.Tensor, target_ids: torch.Tensor, label_ids: torch.Tensor, target_mask: torch.Tensor) -> torch.Tensor:
        b, t = target_ids.shape
        pref = self.prefix(z).to(dtype=self.llm.get_input_embeddings().weight.dtype)
        emb = self.llm.get_input_embeddings()(target_ids)
        inputs = torch.cat([pref, emb], dim=1)
        labels = torch.cat([torch.full((b, self.n_prefix), -100, dtype=torch.long, device=target_ids.device), label_ids], dim=1)
        attn = torch.cat([torch.ones((b, self.n_prefix), dtype=torch.long, device=target_ids.device), target_mask.long()], dim=1)
        out = self.llm(inputs_embeds=inputs, attention_mask=attn, labels=labels)
        return out.loss

    @torch.no_grad()
    def generate(self, z: torch.Tensor, eos_id: int, max_new_tokens: int, do_sample: bool = True, temperature: float = 0.8, top_p: float = 0.9, repetition_penalty: float = 1.15, generator: torch.Generator | None = None) -> list[list[int]]:
        was_training = self.training
        self.eval()
        pref = self.prefix(z).to(dtype=self.llm.get_input_embeddings().weight.dtype)
        attn = torch.ones(pref.shape[:2], dtype=torch.long, device=z.device)
        kwargs = dict(inputs_embeds=pref, attention_mask=attn, max_new_tokens=max_new_tokens, do_sample=do_sample,
                      pad_token_id=eos_id, eos_token_id=eos_id)
        if do_sample:
            kwargs.update(temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty)
            if generator is not None:
                dev = generator.device
                seed = int(torch.randint(0, 2**31 - 1, (1,), generator=generator, device=dev).item())
                torch.manual_seed(seed)
        out = self.llm.generate(**kwargs)
        if was_training:
            self.train()
        return out.detach().cpu().tolist()

    @torch.no_grad()
    def nll(self, z: torch.Tensor, target_ids_list: list[list[int]], tok, device: torch.device, batch_size: int = 16) -> dict[str, float]:
        was_training = self.training
        self.eval()
        amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
        total = 0.0
        ntok = 0
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        for s in range(0, len(target_ids_list), batch_size):
            seqs = target_ids_list[s : s + batch_size]
            m = max(len(x) for x in seqs)
            ids = torch.full((len(seqs), m), pad, dtype=torch.long)
            labels = torch.full((len(seqs), m), -100, dtype=torch.long)
            mask = torch.zeros((len(seqs), m), dtype=torch.long)
            for i, sq in enumerate(seqs):
                ids[i, : len(sq)] = torch.tensor(sq)
                labels[i, : len(sq)] = torch.tensor(sq)
                mask[i, : len(sq)] = 1
            zz = z[s : s + batch_size].float().to(device)
            ids = ids.to(device)
            labels = labels.to(device)
            mask = mask.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss = self.forward(zz, ids, labels, mask) * (labels != -100).sum()
            total += float(loss.item())
            ntok += int((labels != -100).sum().item())
        if was_training:
            self.train()
        nll = total / max(1, ntok)
        return {"token_nll": nll, "perplexity": math.exp(min(nll, 20.0)), "tokens": ntok}


def encode_llm_targets(records: list[dict[str, Any]], tok, max_target_len: int = 160) -> list[list[int]]:
    eos = tok.eos_token_id
    out = []
    for r in records:
        ids = tok(r["target"], add_special_tokens=False).input_ids[: max_target_len - 1]
        out.append(ids + [eos])
    return out


def make_llm_batch(seqs: list[list[int]], pad_id: int, device: torch.device):
    m = max(len(x) for x in seqs)
    ids = torch.full((len(seqs), m), pad_id, dtype=torch.long)
    labels = torch.full((len(seqs), m), -100, dtype=torch.long)
    mask = torch.zeros((len(seqs), m), dtype=torch.long)
    for i, sq in enumerate(seqs):
        ids[i, : len(sq)] = torch.tensor(sq)
        labels[i, : len(sq)] = torch.tensor(sq)
        mask[i, : len(sq)] = 1
    return ids.to(device), labels.to(device), mask.to(device)


def train_mouth(args, device: torch.device) -> None:
    from transformers import AutoTokenizer

    data = Path(args.data)
    run = Path(args.run)
    run.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_records = read_jsonl(data / "npc_train_views.jsonl")
    val_records = read_jsonl(data / "npc_val_views.jsonl")
    ood_records = read_jsonl(data / "limarp_ood_views.jsonl")
    train_targets = encode_llm_targets(train_records, tok, args.max_target_len)
    val_targets = encode_llm_targets(val_records, tok, args.max_target_len)
    ood_targets = encode_llm_targets(ood_records, tok, args.max_target_len)
    log(f"Smol tokens target len mean train={sum(map(len,train_targets))/len(train_targets):.1f} max={max(map(len,train_targets))}; val mean={sum(map(len,val_targets))/len(val_targets):.1f}; OOD mean={sum(map(len,ood_targets))/len(ood_targets):.1f}")
    train = torch.load(Path(args.latent_dir) / "train.pt", map_location="cpu", weights_only=False)
    val = torch.load(Path(args.latent_dir) / "val.pt", map_location="cpu", weights_only=False)
    vq_meta = json.loads((run / "stage2_metrics.json").read_text())
    noise_std = float(vq_meta["val"]["noise_std"])
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    mouth = SmolMouth(state_dim=args.state_dim, n_prefix=args.n_prefix).to(device)
    if args.resume_from:
        ck = torch.load(args.resume_from, map_location=device, weights_only=False)
        mouth.llm.load_state_dict(ck["llm"])
        mouth.projector.load_state_dict(ck["projector"])
        log(f"resumed SmolMouth from {args.resume_from}")
    mouth.llm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.freeze_lm:
        for p in mouth.llm.parameters():
            p.requires_grad_(False)
    mouth.llm.train()
    mouth.projector.train()
    trainable_llm = sum(p.numel() for p in mouth.llm.parameters() if p.requires_grad)
    trainable_proj = sum(p.numel() for p in mouth.projector.parameters() if p.requires_grad)
    log(f"SmolMouth: llm={sum(p.numel() for p in mouth.llm.parameters()):,} projector={sum(p.numel() for p in mouth.projector.parameters()):,} n_prefix={args.n_prefix} noise_std={noise_std:.4f} freeze_lm={args.freeze_lm} trainable_llm={trainable_llm:,} trainable_proj={trainable_proj:,}")
    groups = [{"params": [p for p in mouth.projector.parameters() if p.requires_grad], "lr": args.proj_lr, "weight_decay": 0.01}]
    if trainable_llm > 0:
        groups.append({"params": [p for p in mouth.llm.parameters() if p.requires_grad], "lr": args.llm_lr, "weight_decay": 0.01})
    opt = torch.optim.AdamW(groups)
    steps_per_epoch = math.ceil(len(train_targets) / (args.micro_batch * args.grad_accum))
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * 0.03))))
    rng = random.Random(args.seed + 1)
    history = []
    best = float("inf")
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        mouth.train()
        mouth.projector.train()
        mouth.llm.train()
        if args.freeze_lm:
            # No running-stat update exists in SmolLM; freezing only removes grads.
            pass
        order = list(range(len(train_targets)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(train_targets[i]) + rng.random() * 16)
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        n_micro = 0
        acc = 0
        t0 = time.time()
        for s in range(0, len(order), args.micro_batch):
            idx = order[s : s + args.micro_batch]
            seqs = [train_targets[i] for i in idx]
            ids, labels, mask = make_llm_batch(seqs, tok.pad_token_id, device)
            z = train["target_mean"][idx].float()
            z = z + torch.randn_like(z) * (noise_std * args.noise_mult)
            z = z.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bool(device.type == "cuda" and torch.cuda.is_bf16_supported())):
                loss = mouth(z, ids, labels, mask) / args.grad_accum
            loss.backward()
            total_loss += float(loss.item()) * args.grad_accum
            n_micro += 1
            acc += 1
            if acc >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_(list(mouth.llm.parameters()) + list(mouth.projector.parameters()), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc = 0
                if (n_micro // args.grad_accum) % 200 == 0:
                    log(f"  epoch {epoch} step {n_micro}/{len(order)} loss={total_loss/n_micro:.4f} elapsed={time.time()-t0:.0f}s")
        if acc > 0:
            torch.nn.utils.clip_grad_norm_(list(mouth.llm.parameters()) + list(mouth.projector.parameters()), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        vn = mouth.nll(val["target_mean"].float(), val_targets, tok, device, batch_size=args.nll_batch)
        row = {"epoch": epoch, "train_ce": total_loss / max(1, n_micro), "val_nll": vn["token_nll"], "val_ppl": vn["perplexity"],
               "elapsed_s": time.time() - t0, "lr_llm": sched.get_last_lr()[0]}
        history.append(row)
        ckpt = run / f"smol_epoch{epoch}.pt"
        torch.save({"llm": mouth.llm.state_dict(), "projector": mouth.projector.state_dict(),
                    "config": {"state_dim": args.state_dim, "n_prefix": args.n_prefix}}, ckpt)
        log(f"Epoch {epoch}/{args.epochs} train_ce={row['train_ce']:.4f} val_nll={vn['token_nll']:.4f} val_ppl={vn['perplexity']:.2f} time={row['elapsed_s']:.0f}s")
        if vn["token_nll"] < best:
            best = vn["token_nll"]
            best_epoch = epoch
            shutil.copyfile(ckpt, run / "smol_decoder.pt")
        (run / "smol_metrics.json").write_text(json.dumps({"best_epoch": best_epoch, "best_val_nll": best, "history": history, "noise_std": noise_std, "config": vars(args)}, indent=2, default=str))
    log(f"saved smol_decoder.pt best val NLL={best:.4f} epoch={best_epoch}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--latent-dir", type=Path, default=Path("data/real/latents"))
    p.add_argument("--device", default="auto")
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--n-prefix", type=int, default=8)
    p.add_argument("--max-target-len", type=int, default=160)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--llm-lr", type=float, default=5e-5)
    p.add_argument("--proj-lr", type=float, default=1e-3)
    p.add_argument("--noise-mult", type=float, default=1.0)
    p.add_argument("--nll-batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--freeze-lm", action="store_true")
    p.add_argument("--resume-from", type=str, default="")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    train_mouth(args, device)


if __name__ == "__main__":
    main()
