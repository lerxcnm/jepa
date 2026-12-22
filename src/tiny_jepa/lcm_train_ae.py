"""Train the Stage 1 reconstructive sentence autoencoder on NPCv2 train sentences."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .data import cosine_schedule_with_warmup
from .lcm_ae import SentenceAutoencoder, load_t5_tokenizer, save_ae
from .real_data import read_jsonl


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def tokenize_texts(tok, texts: list[str], max_length: int, chunk: int = 10000) -> list[list[int]]:
    out: list[list[int]] = []
    for s in range(0, len(texts), chunk):
        enc = tok(texts[s : s + chunk], truncation=True, max_length=max_length, padding=False)
        out.extend(enc["input_ids"])
    return out


def make_batch(seqs: list[list[int]], pad_id: int, device: torch.device):
    m = max(len(x) for x in seqs)
    b = len(seqs)
    ids = torch.full((b, m), pad_id, dtype=torch.long)
    mask = torch.zeros((b, m), dtype=torch.long)
    labels = torch.full((b, m), -100, dtype=torch.long)
    for i, x in enumerate(seqs):
        ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
        mask[i, : len(x)] = 1
        labels[i, : len(x)] = torch.tensor(x, dtype=torch.long)
    return ids.to(device), mask.to(device), labels.to(device)


@torch.no_grad()
def val_loss(model: SentenceAutoencoder, seqs: list[list[int]], pad_id: int, device: torch.device,
             batch_size: int = 64, amp: bool = True) -> float:
    was = model.training
    model.eval()
    total = 0.0
    n = 0
    for s in range(0, len(seqs), batch_size):
        ids, mask, labels = make_batch(seqs[s : s + batch_size], pad_id, device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            loss, _ = model(ids, mask, labels)
        total += float(loss.detach().item()) * len(ids)
        n += len(ids)
    if was:
        model.train()
    return total / max(1, n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--out", type=Path, default=Path("runs/lcm_sentence_ae"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--enc-lr", type=float, default=5e-5)
    p.add_argument("--max-length", type=int, default=48)
    p.add_argument("--val-samples", type=int, default=512)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--seed", type=int, default=2029)
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    tok = load_t5_tokenizer()
    pad_id = int(tok.pad_token_id)
    t0 = time.time()
    train_rows = read_jsonl(Path(args.data_dir) / "ae_train.jsonl")
    val_rows = read_jsonl(Path(args.data_dir) / "records_val.jsonl")[: args.val_samples]
    train_texts = [r["text"] for r in train_rows]
    val_texts = [r["target"] for r in val_rows]
    train_ids = tokenize_texts(tok, train_texts, args.max_length)
    val_ids = tokenize_texts(tok, val_texts, args.max_length)
    log(f"tokenized train={len(train_ids)} val={len(val_ids)} in {time.time()-t0:.1f}s")

    model = SentenceAutoencoder(max_length=args.max_length).to(device)
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        log(f"initialized AE from {args.init_from}")
    enc_params, other_params = [], []
    for name, q in model.named_parameters():
        if name.startswith("t5.encoder") or name.startswith("t5.shared"):
            enc_params.append(q)
        else:
            other_params.append(q)
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": enc_params, "lr": args.enc_lr, "weight_decay": 0.01},
    ])
    steps_per_epoch = math.ceil(len(train_ids) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * 0.03))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_schedule_with_warmup(opt, total_steps, warmup))
    log(f"SentenceAE: params={sum(p.numel() for p in model.parameters()):,} latent={model.latent_dim} "
        f"slots={model.n_slots}x{model.slot_dim} epochs={args.epochs} batch={args.batch_size} "
        f"steps/epoch={steps_per_epoch} lr={args.lr} enc_lr={args.enc_lr} amp={amp}")
    rng = random.Random(args.seed + 1)
    history = []
    best = float("inf")
    best_epoch = 0
    opt_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(len(train_ids)))
        rng.shuffle(order)
        order.sort(key=lambda i: len(train_ids[i]) + rng.random() * 4)
        opt.zero_grad(set_to_none=True)
        total = 0.0
        ng = 0
        te = time.time()
        tl = te
        for s in range(0, len(order), args.batch_size):
            idx = order[s : s + args.batch_size]
            seqs = [train_ids[i] for i in idx]
            ids, mask, labels = make_batch(seqs, pad_id, device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                loss, _ = model(ids, mask, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            total += float(loss.detach().item())
            ng += 1
            opt_step += 1
            if opt_step % args.log_every == 0:
                now = time.time()
                log(f"  epoch {epoch} step {opt_step}/{total_steps} train_ce={total/max(1,ng):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} dt={now-tl:.0f}s elapsed={now-te:.0f}s")
                tl = now
            if args.max_steps and opt_step >= args.max_steps:
                stop = True
                break
        vl = val_loss(model, val_ids, pad_id, device, amp=amp)
        row = {"epoch": epoch, "train_ce": total / max(1, ng), "val_ce": vl,
               "epoch_time_s": time.time() - te, "opt_steps": opt_step}
        history.append(row)
        log(f"Epoch {epoch}/{args.epochs} train_ce={row['train_ce']:.4f} val_ce={vl:.4f} time={row['epoch_time_s']:.0f}s")
        ckpt = run / f"ae_epoch{epoch}.pt"
        save_ae(ckpt, model, {"data_dir": str(args.data_dir)})
        if vl < best:
            best = vl
            best_epoch = epoch
            save_ae(run / "ae_best.pt", model, {"data_dir": str(args.data_dir)})
            log(f"  new best val CE={best:.4f} -> {run / 'ae_best.pt'}")
        (run / "ae_metrics.json").write_text(json.dumps({
            "best_epoch": best_epoch, "best_val_ce": best,
            "config": vars(args), "history": history,
        }, indent=2, default=str))
        if stop:
            break
    log(f"SentenceAE done: best val CE={best:.4f} epoch={best_epoch}")


if __name__ == "__main__":
    main()
