"""Evaluate the history-conditioned JEPA-planner mouth on NPCv2 val and LimaRP OOD.

Controls (all share the same raw dialogue history):
  oracle latent | predicted latent | shuffled latent | zero latent
Reports NLL, perplexity, and split-mean-centered semantic cosine.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import ModelConfig
from .real_data import read_jsonl
from .real_ear import ProjectionHead, load_minilm
from .real_eval import _perm, policy_health, stage1_metrics, stage2_metrics
from .real_model import RealPolicy, RealVQModel
from .real_pretrained_eval import encode_stage1
from .real_planner_common import (
    HIST_TOKENS,
    HIST_TURNS,
    PLANNER_LLM,
    TARGET_MAX_TOKENS,
    batch_histories,
    history_ids,
    history_mean_latents,
    load_planner_checkpoint,
    stage3_input,
    stage3_input_dim,
    target_ids,
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_checkpoint(run: Path, explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit)
    for name in ("planner_decoder.pt", "planner_phase2_best.pt", "planner_phase1_best.pt"):
        p = run / name
        if p.exists():
            return p
    raise FileNotFoundError(f"no planner checkpoint found in {run}")


def build_models(run: Path, checkpoint: Path, device: torch.device, state_dim: int = 128,
                 planner_input_dim: int | None = None) -> dict[str, Any]:
    from transformers import AutoTokenizer

    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    s2cfg = json.loads((run / "stage2_metrics.json").read_text())["config"]
    pcfg = json.loads((run / "policy_metrics.json").read_text())["config"]
    vq = RealVQModel(
        cfg, num_codes=int(s2cfg["num_codes"]), max_history=int(s2cfg["history"]),
        predictor_dim=int(s2cfg["predictor_dim"]),
    ).to(device)
    vq.load_state_dict(torch.load(run / "vq.pt", map_location=device, weights_only=True))
    policy = RealPolicy(
        cfg, num_codes=int(pcfg["num_codes"]), max_history=int(pcfg["history"]),
        d_model=int(pcfg["policy_dim"]), n_layers=int(pcfg["policy_layers"]),
    ).to(device)
    policy.load_state_dict(torch.load(run / "policy.pt", map_location=device, weights_only=True))
    stage1_tok, backbone = load_minilm(device)
    head = ProjectionHead(384, out_dim=state_dim).to(device)
    head.load_state_dict(torch.load(run / "projector.pt", map_location=device, weights_only=True))
    head.eval()
    for m in (vq, policy, backbone, head):
        m.eval()
        for q in m.parameters():
            q.requires_grad_(False)
    mouth, ck = load_planner_checkpoint(
        checkpoint, device, state_dim=planner_input_dim if planner_input_dim is not None else state_dim,
    )
    mouth.eval()
    # Fold LoRA into the frozen base weights for fast inference/generation.
    mouth.merge_lora_for_inference()
    smol_tok = AutoTokenizer.from_pretrained(PLANNER_LLM)
    if smol_tok.pad_token_id is None:
        smol_tok.pad_token = smol_tok.eos_token
    return {
        "cfg": cfg, "vq": vq, "policy": policy,
        "stage1_tok": stage1_tok, "backbone": backbone, "head": head,
        "smol_tok": smol_tok, "mouth": mouth, "checkpoint_cfg": ck.get("config", {}),
    }


@torch.no_grad()
def planner_nll_split(mouth, hist_lists: list[list[int]], tgt_lists: list[list[int]],
                      z: torch.Tensor, device: torch.device, batch_size: int, pad_id: int) -> dict[str, float]:
    from .real_planner_common import batch_planner

    was = mouth.training
    mouth.eval()
    n = len(hist_lists)
    order = sorted(range(n), key=lambda i: len(hist_lists[i]) + len(tgt_lists[i]))
    total = 0.0
    ntok = 0
    for s in range(0, n, batch_size):
        idx = order[s : s + batch_size]
        hi, hm, ti, tl, tm = batch_planner(hist_lists, tgt_lists, pad_id, device, indices=idx)
        zz = z[idx].float().to(device)
        loss_sum, cnt = mouth.nll(zz, hi, hm, ti, tl, tm)
        total += loss_sum
        ntok += cnt
    if was:
        mouth.train()
    nll = total / max(1, ntok)
    return {"token_nll": nll, "perplexity": math.exp(min(nll, 20.0)), "tokens": ntok}


@torch.no_grad()
def decode_texts(mouth, z: torch.Tensor, hist_lists: list[list[int]], indices: list[int], tok,
                 device: torch.device, max_new_tokens: int = 96, do_sample: bool = False,
                 temperature: float = 0.8, top_p: float = 0.9, repetition_penalty: float = 1.15,
                 batch_size: int = 8, seed: int = 1) -> list[str]:
    was = mouth.training
    mouth.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    g = torch.Generator(device=device).manual_seed(seed)
    out: list[str] = []
    for s in range(0, len(indices), batch_size):
        idx = indices[s : s + batch_size]
        hi, hm = batch_histories(hist_lists, pad_id, device, indices=idx)
        zz = z[idx].float().to(device)
        ids = mouth.generate(
            zz, hi, hm, tok.eos_token_id, max_new_tokens, do_sample=do_sample,
            temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
            generator=g if do_sample else None,
        )
        out.extend(tok.batch_decode(ids, skip_special_tokens=True))
    if was:
        mouth.train()
    return out


def centered_cosine(emb: torch.Tensor, tgt: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """Cosine after subtracting the split target mean from both sides."""
    return F.cosine_similarity(
        F.normalize(emb - mu, dim=-1), F.normalize(tgt - mu, dim=-1), dim=-1,
    )


@torch.no_grad()
def centered_semantic(mouth, stage1_tok, backbone, head, cache: dict[str, torch.Tensor],
                      recs: list[dict[str, Any]], hist_lists: list[list[int]], z: torch.Tensor,
                      subset: list[int], tok, device: torch.device, max_new_tokens: int,
                      decode_batch: int) -> dict[str, Any]:
    texts = decode_texts(
        mouth, z, hist_lists, subset, tok, device, max_new_tokens=max_new_tokens,
        do_sample=False, batch_size=decode_batch,
    )
    keys = [(recs[i]["system"], t) for i, t in zip(subset, texts)]
    emb = encode_stage1(stage1_tok, backbone, head, keys, device, batch_size=128)
    # Subtract the split's target mean BEFORE L2 normalization for both sides.
    mu = cache["target_orig"].float().mean(dim=0, keepdim=True)
    tgt = cache["target_orig"][subset].float()
    cos = centered_cosine(emb, tgt, mu)
    return {
        "mean_cosine": float(cos.mean()), "median_cosine": float(cos.median()),
        "preview": texts[:2],
    }


def evaluate_split(split: str, recs: list[dict[str, Any]], cache: dict[str, torch.Tensor],
                   models: dict[str, Any], args, device: torch.device) -> dict[str, Any]:
    vq, policy, mouth = models["vq"], models["policy"], models["mouth"]
    tok = models["smol_tok"]
    n = len(recs)
    s1 = stage1_metrics(cache)
    s2 = stage2_metrics(vq, cache, device, split_seed=args.eval_seed)
    pred = s2.pop("_pred")
    codes = s2.pop("_codes")
    ph = policy_health(policy, cache, codes, device, batch=512, seed=args.eval_seed + 3)
    hist = [history_ids(r, tok, args.hist_tokens, args.hist_turns) for r in recs]
    tgt = [target_ids(r, tok, args.target_max) for r in recs]
    z_true_raw = cache["target_mean"].float()
    hm = None if args.latent_centering == "raw" else history_mean_latents(cache["hist_latents"], cache["hist_valid"])
    z_true = stage3_input(z_true_raw, hm, args.latent_centering)
    pred = stage3_input(pred, hm, args.latent_centering)
    zero = torch.zeros_like(z_true)
    shuffled = z_true[_perm(n, args.eval_seed + 2)]
    modes = {"oracle": z_true, "predicted": pred, "shuffled_latent": shuffled, "zero_latent": zero}
    nll = {}
    for name, z in modes.items():
        t0 = time.time()
        nll[name] = planner_nll_split(mouth, hist, tgt, z, device, args.nll_batch, tok.pad_token_id)
        log(f"  {split} {name} NLL={nll[name]['token_nll']:.4f} ppl={nll[name]['perplexity']:.2f} ({time.time()-t0:.0f}s)")
    m = min(args.eval_samples, n)
    subset = _perm(n, args.eval_seed + 10).tolist()[:m]
    sim: dict[str, Any] = {}
    previews: dict[str, Any] = {}
    if m > 0:
        for name, z in modes.items():
            t0 = time.time()
            sem = centered_semantic(
                mouth, models["stage1_tok"], models["backbone"], models["head"], cache, recs, hist,
                z, subset, tok, device, args.semantic_max_new, args.decode_batch,
            )
            previews[name] = sem.pop("preview")
            sim[name] = sem
            log(f"  {split} {name} centered_cos={sim[name]['mean_cosine']:.4f} ({time.time()-t0:.0f}s)")
    else:
        for name in modes:
            sim[name] = {"mean_cosine": None, "median_cosine": None}
    gates = {
        "stage1_rank_at_least_0.5": bool(s1["geometry"]["rank_fraction"] >= 0.5),
        "stage1_cross_view_retrieval_at_least_0.5": bool(s1["same_target_view_retrieval_top1"] >= 0.5),
        "stage2_active_at_least_half_codes": bool(s2["active_codes"] >= vq.num_codes // 2),
        "stage2_perplexity_at_least_half_codes": bool(s2["code_perplexity"] >= vq.num_codes / 2),
        "stage2_shuffled_history_error_at_least_2x": bool(s2["shuffled_over_normal_mse"] >= 2.0),
        "stage2_r2_vs_nochange_positive": bool(s2["r2_vs_nochange"] > 0.0),
        "stage3_predicted_nll_lower_than_shuffled": bool(nll["predicted"]["token_nll"] < nll["shuffled_latent"]["token_nll"]),
        "stage3_predicted_nll_lower_than_zero": bool(nll["predicted"]["token_nll"] < nll["zero_latent"]["token_nll"]),
        "stage3_oracle_nll_lower_than_predicted": bool(nll["oracle"]["token_nll"] < nll["predicted"]["token_nll"]),
    }
    if m > 0:
        gates.update({
            "stage3_predicted_semantic_above_shuffled_and_zero": bool(
                sim["predicted"]["mean_cosine"] > sim["shuffled_latent"]["mean_cosine"]
                and sim["predicted"]["mean_cosine"] > sim["zero_latent"]["mean_cosine"]
            ),
            "stage3_shuffled_zero_semantic_drop_0.1": bool(
                (sim["predicted"]["mean_cosine"] - max(sim["shuffled_latent"]["mean_cosine"], sim["zero_latent"]["mean_cosine"])) >= 0.1
            ),
            "stage3_shuffled_zero_nll_gap_0.5": bool(
                min(nll["shuffled_latent"]["token_nll"], nll["zero_latent"]["token_nll"]) - nll["predicted"]["token_nll"] >= 0.5
            ),
        })
    return {
        "split": split, "n": n, "stage1": s1, "stage2": s2, "policy": ph,
        "stage3": {"nll": nll, "semantic": sim, "decoded_preview": previews},
        "gates": gates, "all_pass": bool(all(gates.values())),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, default=Path("runs/real_pt_planner"))
    p.add_argument("--checkpoint", type=str, default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--splits", nargs="+", default=["val", "ood"], choices=["val", "ood"])
    p.add_argument("--state-dim", type=int, default=128)
    p.add_argument("--hist-turns", type=int, default=HIST_TURNS)
    p.add_argument("--hist-tokens", type=int, default=HIST_TOKENS)
    p.add_argument("--target-max", type=int, default=TARGET_MAX_TOKENS)
    p.add_argument("--eval-seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=300)
    p.add_argument("--semantic-max-new", type=int, default=96)
    p.add_argument("--latent-centering", choices=("raw", "history-mean", "dual"), default="raw")
    p.add_argument("--nll-batch", type=int, default=8)
    p.add_argument("--decode-batch", type=int, default=8)
    p.add_argument("--from-partial", action="store_true")
    p.add_argument("--limit", type=int, default=0, help="Debug only: evaluate first N records per split")
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    run = Path(args.run)
    data = Path(args.data)
    ckpt = resolve_checkpoint(run, args.checkpoint or None)
    planner_dim = stage3_input_dim(args.state_dim, args.latent_centering)
    log(f"loading planner checkpoint {ckpt} (latent_centering={args.latent_centering}, input_dim={planner_dim})")
    models = build_models(run, ckpt, device, args.state_dim, planner_input_dim=planner_dim)
    log(f"planner checkpoint config: {models['checkpoint_cfg']}")
    rec_files = {"val": "npc_val_views.jsonl", "ood": "limarp_ood_views.jsonl"}
    partial_path = run / "planner_eval_partial.json"
    report: dict[str, Any] = {}
    if args.from_partial and partial_path.exists():
        try:
            report = json.loads(partial_path.read_text())
        except json.JSONDecodeError:
            report = {}
        for key in ("_meta", "qualitative"):
            report.pop(key, None)
        log(f"reusing partial splits: {list(report)}")
    report["_meta"] = {
        "checkpoint": str(ckpt),
        "checkpoint_config": models["checkpoint_cfg"],
        "eval_samples": args.eval_samples,
        "eval_seed": args.eval_seed,
        "hist_turns": args.hist_turns,
        "hist_tokens": args.hist_tokens,
        "target_max": args.target_max,
        "latent_centering": args.latent_centering,
        "planner_input_dim": planner_dim,
        "semantic_metric": "cosine(normalize(encode(text) - split_mean(target_orig)), normalize(target_orig - split_mean(target_orig)))",
    }
    for sp in args.splits:
        if sp in report and args.from_partial:
            log(f"split {sp} already in partial report; skipping")
            continue
        log(f"evaluating {sp}")
        recs = read_jsonl(data / rec_files[sp])
        cache = torch.load(data / f"latents/{sp}.pt", map_location="cpu", weights_only=False)
        if args.limit:
            full_n = len(recs)
            recs = recs[: args.limit]
            cache = {
                k: (v[: args.limit] if torch.is_tensor(v) and v.ndim > 0 and v.shape[0] == full_n else v)
                for k, v in cache.items()
            }
            log(f"DEBUG limit={args.limit}")
        t0 = time.time()
        report[sp] = evaluate_split(sp, recs, cache, models, args, device)
        log(f"{sp} done in {time.time()-t0:.0f}s all_pass={report[sp]['all_pass']} gates={report[sp]['gates']}")
        partial_path.write_text(json.dumps(report, indent=2))
    # If both splits are present, write the final summary JSON.
    if "val" in report and "ood" in report:
        (run / "planner_eval.json").write_text(json.dumps(report, indent=2))
        log(f"wrote {run / 'planner_eval.json'}")
    for sp in ("val", "ood"):
        if sp not in report:
            continue
        r = report[sp]
        s1, s2, s3 = r["stage1"], r["stage2"], r["stage3"]
        print(f"\n=== {sp} n={r['n']} ===")
        print("stage1", {k: round(s1["geometry"][k], 4) for k in ("rank_fraction", "mean_offdiag_cosine", "fraction_dead_dims_lt_0.05")},
              "retrieval", round(s1["same_target_view_retrieval_top1"], 4))
        print("stage2", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in s2.items() if k != "code_counts"})
        print("policy", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["policy"].items()})
        print("NLL", {k: {kk: round(vv, 4) for kk, vv in d.items()} for k, d in s3["nll"].items()})
        print("centered semantic", {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in d.items()} for k, d in s3["semantic"].items()})
        print("gates", sum(r["gates"].values()), "/", len(r["gates"]), "all_pass", r["all_pass"])


if __name__ == "__main__":
    main()
