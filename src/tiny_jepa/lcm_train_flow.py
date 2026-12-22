"""Train the conditional flow-matching latent predictor with CFG context dropout."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

from .data import cosine_schedule_with_warmup
from .lcm_flow import LatentFlowModel, save_flow


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


@torch.no_grad()
def val_loss(model: LatentFlowModel, val: dict, eps_fixed: torch.Tensor, tau_fixed: torch.Tensor,
             device: torch.device, batch_size: int = 512) -> float:
    was = model.training
    model.eval()
    total = 0.0
    n = len(val["target_mean"])
    for s in range(0, n, batch_size):
        sl = slice(s, min(s + batch_size, len(val["target_mean"])))
        hl = val["hist_latents"][sl].float().to(device)
        hv = val["hist_valid"][sl].bool().to(device)
        hr = val["hist_roles"][sl].long().to(device)
        z1 = val["target_mean"][sl].float().to(device)
        eps = eps_fixed[sl].to(device)
        tau = tau_fixed[sl].to(device)
        loss = model.flow_loss(hl, hv, hr, z1, eps=eps, tau=tau, drop_context=None)
        total += float(loss.item()) * len(z1)
    if was:
        model.train()
    return total / max(1, n)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=Path("data/lcm_sentence"))
    p.add_argument("--latents", type=Path, default=Path("data/lcm_sentence/latents"))
    p.add_argument("--out", type=Path, default=Path("runs/lcm_flow_matching"))
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--cfg-dropout", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--ctx-layers", type=int, default=4)
    p.add_argument("--vel-layers", type=int, default=2)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--ff-mult", type=int, default=4)
    p.add_argument("--time-dim", type=int, default=128)
    p.add_argument("--val-samples", type=int, default=2500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=2040)
    p.add_argument("--max-steps", type=int, default=0)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    run = Path(args.out)
    run.mkdir(parents=True, exist_ok=True)
    train = torch.load(Path(args.latents) / "train.pt", map_location="cpu", weights_only=False)
    val = torch.load(Path(args.latents) / "val.pt", map_location="cpu", weights_only=False)
    n_val = min(args.val_samples, len(val["target_mean"]))
    val = {k: (v[:n_val] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == len(val["target_mean"]) else v)
           for k, v in val.items()}
    g_val = torch.Generator().manual_seed(args.seed + 101)
    val_eps = torch.randn((n_val, train["target_mean"].shape[-1]), generator=g_val)
    val_tau = torch.rand((n_val,), generator=g_val)

    model = LatentFlowModel(
        latent_dim=int(train["target_mean"].shape[-1]), history=int(train["hist_latents"].shape[1]),
        d_model=args.d_model, ctx_layers=args.ctx_layers, vel_layers=args.vel_layers,
        n_heads=args.n_heads, ff_mult=args.ff_mult, time_dim=args.time_dim,
        dropout=args.dropout, cfg_dropout=args.cfg_dropout,
    ).to(device)
    n_params = sum(q.numel() for q in model.parameters())
    log(f"LatentFlowModel params={n_params:,} ctx={sum(q.numel() for q in model.context_encoder.parameters()):,} "
        f"vel={sum(q.numel() for q in model.velocity.parameters()):,} cfg_dropout={args.cfg_dropout}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_train = len(train["target_mean"])
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, cosine_schedule_with_warmup(opt, total_steps, max(1, int(total_steps * 0.05))),
    )
    rng = random.Random(args.seed + 7)
    history = []
    best = float("inf")
    best_epoch = 0
    opt_step = 0
    stop = False
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = list(range(n_train))
        rng.shuffle(order)
        tot = 0.0
        nb = 0
        te = time.time()
        tl = te
        for s in range(0, n_train, args.batch_size):
            idx = torch.tensor(order[s : s + args.batch_size], dtype=torch.long)
            hl = train["hist_latents"][idx].float().to(device)
            hv = train["hist_valid"][idx].bool().to(device)
            hr = train["hist_roles"][idx].long().to(device)
            z1 = train["target_mean"][idx].float().to(device)
            eps = torch.randn_like(z1)
            tau = torch.rand((len(idx),), device=device)
            drop = torch.rand((len(idx),), device=device) < args.cfg_dropout
            loss = model.flow_loss(hl, hv, hr, z1, eps=eps, tau=tau, drop_context=drop)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss.detach().item())
            nb += 1
            opt_step += 1
            if opt_step % args.log_every == 0:
                now = time.time()
                log(f"  epoch {epoch} step {opt_step}/{total_steps} flow_mse={tot/max(1,nb):.4f} "
                    f"lr={sched.get_last_lr()[0]:.2e} dt={now-tl:.0f}s elapsed={now-te:.0f}s")
                tl = now
            if args.max_steps and opt_step >= args.max_steps:
                stop = True
                break
        vl = val_loss(model, val, val_eps, val_tau, device)
        row = {"epoch": epoch, "train_flow_mse": tot / max(1, nb), "val_flow_mse": vl,
               "epoch_time_s": time.time() - te, "opt_steps": opt_step}
        history.append(row)
        log(f"Epoch {epoch}/{args.epochs} train_mse={row['train_flow_mse']:.4f} val_mse={vl:.4f} "
            f"time={row['epoch_time_s']:.0f}s")
        if vl < best:
            best = vl
            best_epoch = epoch
            save_flow(run / "cfm_best.pt", model, {
                "n_heads": args.n_heads, "ff_mult": args.ff_mult, "dropout": args.dropout,
                "solver": "heun", "steps": 16,
            })
            log(f"  new best val flow MSE={best:.4f} -> {run / 'cfm_best.pt'}")
        (run / "flow_metrics.json").write_text(json.dumps({
            "best_epoch": best_epoch, "best_val_flow_mse": best,
            "params": n_params, "config": vars(args), "history": history,
        }, indent=2, default=str))
        if stop:
            break
    log(f"CFM training done: best val MSE={best:.4f} epoch={best_epoch}")


if __name__ == "__main__":
    main()
