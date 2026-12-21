"""Tiny autonomous policy head over frozen VQ action codes.

Frozen: Option B encoder/decoder and the K-code VQ-IDM + forward predictor.
Trained: a small MLP policy p(k | z_t), where z_t is the frozen encoder's
history state. Training targets are IDM-inferred codes for train edges; no
human move labels are used. Test-time rollouts use only policy-sampled codes
and the frozen predictor/decoder (no z_{t+1} access).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .config import RunConfig
from .data import STYLE_TO_ID, DialogueData, encode_texts
from .evaluate import _decode_batches
from .model import Decoder, Encoder, count_parameters
from .semantics import detect_move, has_word
from .tokenizer import WordTokenizer
from .unsupervised_vq import VQTransitionModel, load_pairs, code_health
from .world import MOVES


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class PolicyMLP(nn.Module):
    """p(k_t | z_t); z_t is the encoder's history-state summary."""

    def __init__(self, state_dim: int, num_codes: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_codes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def policy_metrics(logits: torch.Tensor, targets: torch.Tensor) -> dict[str, Any]:
    probs = torch.softmax(logits.float(), dim=-1)
    logp = torch.log_softmax(logits.float(), dim=-1)
    top3 = logits.topk(min(3, logits.shape[-1]), dim=-1).indices
    entropy = -(probs * logp).sum(dim=-1)
    return {
        "n": int(logits.shape[0]),
        "ce": float(F.cross_entropy(logits.float(), targets).item()),
        "top1": float((logits.argmax(dim=-1) == targets).float().mean().item()),
        "top3": float((top3 == targets[:, None]).any(dim=-1).float().mean().item()),
        "mean_entropy_nats": float(entropy.mean().item()),
        "mean_max_prob": float(probs.max(dim=-1).values.mean().item()),
    }


def train_policy(
    data: DialogueData,
    state_latents: torch.Tensor,
    vq: VQTransitionModel,
    base_cfg: RunConfig,
    run_dir: Path,
    device: torch.device,
    *,
    epochs: int = 80,
    batch_size: int = 256,
    lr: float = 1e-3,
    hidden: int = 128,
    seed: int = 11,
) -> tuple[PolicyMLP, dict[str, Any], dict[str, torch.Tensor]]:
    set_seed(seed)
    vq.eval()
    for p in vq.parameters():
        p.requires_grad_(False)

    train = load_pairs(data, state_latents, "train")
    val = load_pairs(data, state_latents, "val")
    with torch.no_grad():
        k_train, _ = vq.infer_codes(train["z_t"].to(device), train["z_next"].to(device))
        k_val, _ = vq.infer_codes(val["z_t"].to(device), val["z_next"].to(device))
    train_z, train_k = train["z_t"].to(device), k_train.to(device)
    val_z, val_k = val["z_t"].to(device), k_val.to(device)
    policy = PolicyMLP(state_latents.shape[-1], vq.num_codes, hidden=hidden).to(device)
    log(
        f"Policy: params={count_parameters(policy):,} state_dim={state_latents.shape[-1]} codes={vq.num_codes} "
        f"train={len(train_z)} val={len(val_z)}"
    )
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=0.01)
    steps = math.ceil(len(train_z) / batch_size)
    total = steps * epochs
    warmup = max(1, int(total * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda step: (
            float(step + 1) / warmup if step < warmup
            else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
        ),
    )
    rng = random.Random(seed)
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    for epoch in range(1, epochs + 1):
        policy.train()
        order = torch.randperm(len(train_z))
        total_ce = 0.0
        n_batches = 0
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size].to(device)
            logits = policy(train_z[idx])
            loss = F.cross_entropy(logits, train_k[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            sched.step()
            total_ce += float(loss.item())
            n_batches += 1
        policy.eval()
        with torch.no_grad():
            val_metrics = policy_metrics(policy(val_z), val_k)
        row = {
            "epoch": epoch,
            "train_ce": total_ce / n_batches,
            "val_ce": val_metrics["ce"],
            "val_top1": val_metrics["top1"],
            "val_top3": val_metrics["top3"],
            "val_entropy": val_metrics["mean_entropy_nats"],
            "lr": sched.get_last_lr()[0],
        }
        history.append(row)
        if val_metrics["ce"] < best_val:
            best_val = val_metrics["ce"]
            best_epoch = epoch
            best_state = copy.deepcopy(policy.state_dict())
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            log(
                f"  epoch {epoch:02d}/{epochs} train_ce={row['train_ce']:.4f} val_ce={row['val_ce']:.4f} "
                f"val_top1={row['val_top1']:.3f} val_top3={row['val_top3']:.3f} entropy={row['val_entropy']:.3f}"
            )
    assert best_state is not None
    policy.load_state_dict(best_state)
    policy.eval()
    meta = {
        "best_epoch": best_epoch,
        "best_val_ce": best_val,
        "history": history,
        "config": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "hidden": hidden, "seed": seed},
        "params": count_parameters(policy),
        "target_codes_train": code_health(train_k.cpu(), vq.num_codes),
        "target_codes_val": code_health(val_k.cpu(), vq.num_codes),
    }
    torch.save({"model": policy.state_dict(), "meta": meta}, run_dir / "policy.pt")
    (run_dir / "policy_metrics.json").write_text(json.dumps(meta, indent=2))
    log(f"saved {run_dir / 'policy.pt'} (best val CE={best_val:.4f} at epoch {best_epoch})")
    return policy, meta, {"train_k": train_k.cpu(), "val_k": val_k.cpu()}


@torch.no_grad()
def test_policy_health(
    policy: PolicyMLP,
    vq: VQTransitionModel,
    data: DialogueData,
    state_latents: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    test = load_pairs(data, state_latents, "test")
    z_t, z_next = test["z_t"].to(device), test["z_next"].to(device)
    # IDM-inferred test codes are used only to score the policy, never during rollouts.
    k_true, _ = vq.infer_codes(z_t, z_next)
    logits = policy(z_t)
    metrics = policy_metrics(logits, k_true)
    metrics["idm_test_code_health"] = code_health(k_true.cpu(), vq.num_codes)
    metrics["argmax_test_code_health"] = code_health(logits.argmax(dim=-1).cpu(), vq.num_codes)
    return metrics


def _score_text(text: str, node: dict[str, Any], expected_actor: str) -> dict[str, Any]:
    speaker_ok = text.strip().lower().startswith(expected_actor + ":")
    place_ok = has_word(text, node["place"])
    keepsake_ok = has_word(text, node["keepsake"])
    move = detect_move(text)
    move_ok = move is not None
    return {
        "speaker": bool(speaker_ok),
        "place": bool(place_ok),
        "keepsake": bool(keepsake_ok),
        "move_detected": bool(move_ok),
        "detected_move": move,
        "valid": bool(speaker_ok and place_ok and keepsake_ok and move_ok),
    }


@torch.no_grad()
def run_autonomous(
    mode: str,
    start_ids: list[int],
    *,
    policy: PolicyMLP,
    vq: VQTransitionModel,
    decoder: Decoder,
    encoder: Encoder,
    data: DialogueData,
    tokenizer: WordTokenizer,
    state_latents: torch.Tensor,
    cfg: RunConfig,
    device: torch.device,
    steps: int = 4,
    seed: int = 123,
    amp: bool = True,
) -> dict[str, Any]:
    """Roll out without ever reading a ground-truth next state or label."""
    assert mode in ("latent", "reencoded")
    policy.eval()
    vq.eval()
    decoder.eval()
    encoder.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    start_ids_t = torch.tensor(start_ids, dtype=torch.long)
    nodes = [data.nodes[i] for i in start_ids]
    z = state_latents[start_ids_t, 1].to(device).float()
    z_start = z.clone()
    transcripts = [n["views"][1] for n in nodes]
    actors = [n["actor"] for n in nodes]
    listeners = [n["listener"] for n in nodes]
    codes_steps: list[torch.Tensor] = []
    texts_steps: list[list[str]] = []
    metrics_steps: list[dict[str, Any]] = []
    step_texts: list[dict[str, Any]] = []
    max_new = cfg.model.max_target_len - 1

    for step in range(1, steps + 1):
        logits = policy(z)
        probs = torch.softmax(logits, dim=-1)
        k = torch.multinomial(probs, 1, generator=gen).squeeze(-1)
        code_vec = vq.codebook[k].to(device)
        z_pred = vq.predictor(z, code_vec).float()
        style = torch.tensor([STYLE_TO_ID[a] for a in listeners], dtype=torch.long, device=device)
        texts = _decode_batches(decoder, z_pred.cpu(), style.cpu(), tokenizer, max_new, device, amp, batch_size=128)
        codes_steps.append(k.detach().cpu())
        texts_steps.append(texts)
        scores = [_score_text(t, n, a) for t, n, a in zip(texts, nodes, listeners)]
        if mode == "latent":
            z_next = z_pred
        else:
            transcripts = [tr + " " + t.strip() for tr, t in zip(transcripts, texts)]
            z_next = encode_texts(
                encoder, transcripts, tokenizer, cfg.model.max_input_len,
                batch_size=64, device=device, use_amp=amp,
            ).to(device).float()
        cos_in_pred = F.cosine_similarity(z, z_pred, dim=-1)
        cos_next_start = F.cosine_similarity(z_next, z_start, dim=-1)
        cos_pred_next = F.cosine_similarity(z_pred, z_next, dim=-1)
        cos_next_in = F.cosine_similarity(z_next, z, dim=-1)
        metrics_steps.append({
            "step": step,
            "mean_norm_input": float(z.norm(dim=-1).mean().item()),
            "mean_norm_pred": float(z_pred.norm(dim=-1).mean().item()),
            "mean_norm_next": float(z_next.norm(dim=-1).mean().item()),
            "mean_cos_input_pred": float(cos_in_pred.mean().item()),
            "mean_cos_next_start": float(cos_next_start.mean().item()),
            "mean_cos_pred_next": float(cos_pred_next.mean().item()),
            "mean_cos_next_input": float(cos_next_in.mean().item()),
            "semantic": {
                "speaker": sum(s["speaker"] for s in scores) / len(scores),
                "place": sum(s["place"] for s in scores) / len(scores),
                "keepsake": sum(s["keepsake"] for s in scores) / len(scores),
                "move_detected": sum(s["move_detected"] for s in scores) / len(scores),
                "valid": sum(s["valid"] for s in scores) / len(scores),
            },
        })
        step_texts.append({
            "step": step,
            "codes": k.detach().cpu().tolist(),
            "texts": texts,
            "valid": [s["valid"] for s in scores],
        })
        z = z_next
        actors, listeners = listeners, actors

    all_codes = torch.cat(codes_steps).cpu()
    return {
        "mode": mode,
        "seed": seed,
        "n_trajectories": len(start_ids),
        "steps": metrics_steps,
        "sampled_code_health": code_health(all_codes, vq.num_codes),
        "step_data": step_texts,
        "start_ids": start_ids,
    }


def format_transcripts(
    rollout: dict[str, Any], data: DialogueData, n: int = 5
) -> list[dict[str, Any]]:
    out = []
    start_ids = rollout["start_ids"]
    for i in range(min(n, len(start_ids))):
        node = data.nodes[start_ids[i]]
        steps = []
        for sd in rollout["step_data"]:
            steps.append({"code": sd["codes"][i], "text": sd["texts"][i], "valid": sd["valid"][i]})
        out.append({
            "start_node": start_ids[i],
            "place": node["place"],
            "keepsake": node["keepsake"],
            "pair": node["pair"],
            "last_speaker": node["actor"],
            "steps": steps,
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny policy + autonomous rollout sanity check")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-run", type=Path, default=Path("runs/optionB_infonce"))
    parser.add_argument("--vq-run", type=Path, default=Path("runs/unsup_vq_idm_k16"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--num-transcripts", type=int, default=5)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--device-seed", type=int, default=2029)
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    set_seed(args.seed)
    args.run.mkdir(parents=True, exist_ok=True)
    base_cfg = RunConfig.load(args.base_run / "config.json")
    tokenizer = WordTokenizer.load(args.base_run / "tokenizer.json")
    data = DialogueData(args.data, base_cfg.model, tokenizer)
    base_cache = torch.load(args.base_run / "stage2_cache.pt", map_location="cpu", weights_only=False)
    state_latents = base_cache["state_latents"].float()
    vq_ckpt = torch.load(args.vq_run / "vq_idm.pt", map_location=device, weights_only=False)
    vq_cfg = vq_ckpt["meta"]["config"]
    vq = VQTransitionModel(base_cfg, num_codes=int(vq_cfg["num_codes"]), idm_hidden=int(vq_cfg["idm_hidden"])).to(device)
    vq.load_state_dict(vq_ckpt["model"])
    vq.eval()
    for p in vq.parameters():
        p.requires_grad_(False)
    log(
        f"frozen VQ from {args.vq_run} (codes={vq.num_codes}); frozen Option B from {args.base_run}; "
        f"trainable policy only"
    )
    policy, pmeta, _ = train_policy(
        data, state_latents, vq, base_cfg, args.run, device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, hidden=args.hidden, seed=args.seed,
    )
    health = test_policy_health(policy, vq, data, state_latents, device)

    # Frozen Stage 1 encoder and Stage 3 decoder from Option B.
    encoder = Encoder(base_cfg.model).to(device)
    encoder.load_state_dict(torch.load(args.base_run / "encoder.pt", map_location=device, weights_only=True))
    encoder.eval()
    decoder = Decoder(base_cfg.model, data.num_styles).to(device)
    decoder.load_state_dict(torch.load(args.base_run / "decoder.pt", map_location=device, weights_only=True))
    decoder.eval()
    for p in list(encoder.parameters()) + list(decoder.parameters()):
        p.requires_grad_(False)

    # Test starting states = the 120 test-set context nodes. No future data.
    start_ids = [nid for nid in data.by_split["test"] if any(e["context_id"] == nid for e in data.edges if e["split"] == "test")]
    log(f"autonomous test starting states={len(start_ids)}; steps={args.steps}; no target z_(t+1) or move labels read")
    one_step = run_autonomous(
        "latent", start_ids, policy=policy, vq=vq, decoder=decoder, encoder=encoder,
        data=data, tokenizer=tokenizer, state_latents=state_latents, cfg=base_cfg, device=device,
        steps=1, seed=args.device_seed, amp=amp,
    )
    latent = run_autonomous(
        "latent", start_ids, policy=policy, vq=vq, decoder=decoder, encoder=encoder,
        data=data, tokenizer=tokenizer, state_latents=state_latents, cfg=base_cfg, device=device,
        steps=args.steps, seed=args.device_seed + 1, amp=amp,
    )
    reencoded = run_autonomous(
        "reencoded", start_ids, policy=policy, vq=vq, decoder=decoder, encoder=encoder,
        data=data, tokenizer=tokenizer, state_latents=state_latents, cfg=base_cfg, device=device,
        steps=args.steps, seed=args.device_seed + 2, amp=amp,
    )

    lat_health = latent["sampled_code_health"]
    re_health = reencoded["sampled_code_health"]
    one_sem = one_step["steps"][0]["semantic"]
    lat_last = latent["steps"][-1]["semantic"]
    re_last = reencoded["steps"][-1]["semantic"]
    gates = {
        "policy_active_sampled_codes_at_least_4": bool(lat_health["active_codes"] >= 4),
        "policy_sampled_code_perplexity_at_least_3": bool(lat_health["perplexity"] >= 3.0),
        "policy_predictive_entropy_at_least_0.5_nats": bool(health["mean_entropy_nats"] >= 0.5),
        "one_step_valid_transition_at_least_0.65": bool(one_sem["valid"] >= 0.65),
        "pure_latent_step4_valid_at_least_0.5": bool(lat_last["valid"] >= 0.5),
        "reencoded_step4_valid_at_least_0.5": bool(re_last["valid"] >= 0.5),
    }
    report = {
        "policy_health_test": health,
        "one_step": one_step,
        "pure_latent_rollout": latent,
        "reencoded_text_rollout": reencoded,
        "one_step_semantic": one_sem,
        "gates": gates,
        "all_pass": bool(all(gates.values())),
        "example_transcripts_latent": format_transcripts(latent, data, args.num_transcripts),
        "example_transcripts_reencoded": format_transcripts(reencoded, data, args.num_transcripts),
        "note": "Policy sees only frozen z_t (or its own predicted/re-encoded state during rollout). Test IDM codes are used only for policy top-1/top-3 health, never for generation.",
    }
    (args.run / "policy_eval.json").write_text(json.dumps(report, indent=2))

    print("\nPOLICY HEALTH (test):", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in health.items() if k != "idm_test_code_health"})
    print("one-step semantic:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in one_sem.items() if k != "detected_move"})
    for name, r in (("pure-latent", latent), ("reencoded", reencoded)):
        print(f"\n{name} rollout code health:", r["sampled_code_health"])
        for st in r["steps"]:
            print(
                f"  step {st['step']}: norm in/pred/next={st['mean_norm_input']:.3f}/{st['mean_norm_pred']:.3f}/{st['mean_norm_next']:.3f} "
                f"cos(in,pred)={st['mean_cos_input_pred']:.3f} cos(next,start)={st['mean_cos_next_start']:.3f} "
                f"cos(pred,next)={st['mean_cos_pred_next']:.3f} valid={st['semantic']['valid']:.3f}"
            )
    print("\nGates:")
    for key, val in gates.items():
        print(f"  {'PASS' if val else 'FAIL'}  {key}")
    print("all_pass=", report["all_pass"])
    for name, traj_list in (("PURE-LATENT", report["example_transcripts_latent"]), ("REENCODED", report["example_transcripts_reencoded"])):
        print(f"\n===== {name} TRANSCRIPTS =====")
        for i, traj in enumerate(traj_list, 1):
            print(f"[{i}] start node={traj['start_node']} place={traj['place']} keepsake={traj['keepsake']} pair={traj['pair']}")
            for st in traj["steps"]:
                print(f"    k={st['code']:02d} valid={st['valid']} | {st['text']}")
    print("\nexample one-step:", one_step["step_data"][0]["texts"][0])


if __name__ == "__main__":
    main()
