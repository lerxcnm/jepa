from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from .config import RunConfig
from .data import STYLE_TO_ID, DialogueData, encode_views, pad_encoded
from .model import Decoder, Encoder, Predictor, count_parameters
from .semantics import aggregate_scores, score_generation
from .sigreg import SIGReg, effective_rank, geometry_report, rank_fraction
from .tokenizer import WordTokenizer
from .world import (
    CHARACTERS,
    KEEPSAKES,
    MOODS,
    MOVES,
    PLACES,
    PROMISES,
    TRUSTS,
)

ATTR_VALUES: dict[str, list[str]] = {
    "place": PLACES,
    "keepsake": KEEPSAKES,
    "actor": CHARACTERS,
    "trust": TRUSTS,
    "mood": MOODS,
    "promise": PROMISES,
    "move": MOVES,
}


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def _load_models(
    run_dir: Path,
    cfg: RunConfig,
    data: DialogueData,
    device: torch.device,
    decoder_file: str = "decoder.pt",
) -> tuple[Encoder, Predictor, Decoder, dict[str, torch.Tensor]]:
    encoder = Encoder(cfg.model).to(device)
    predictor = Predictor(cfg.model).to(device)
    decoder = Decoder(cfg.model, data.num_styles).to(device)
    encoder.load_state_dict(torch.load(run_dir / "encoder.pt", map_location=device, weights_only=True))
    predictor.load_state_dict(torch.load(run_dir / "predictor.pt", map_location=device, weights_only=True))
    decoder.load_state_dict(torch.load(run_dir / decoder_file, map_location=device, weights_only=True))
    encoder.eval()
    predictor.eval()
    decoder.eval()
    cache = torch.load(run_dir / "stage2_cache.pt", map_location="cpu", weights_only=False)
    return encoder, predictor, decoder, cache


def _probe_accuracy(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    n_classes: int,
    device: torch.device,
    seed: int = 0,
    steps: int = 300,
) -> float:
    """Train a plain linear probe; no nonlinear readout can rescue a bad latent."""
    torch.manual_seed(seed)
    probe = torch.nn.Linear(x_train.shape[-1], n_classes).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=3e-3, weight_decay=1e-4)
    x_train = x_train.to(device)
    y_train = y_train.to(device)
    n = x_train.shape[0]
    for step in range(steps):
        idx = torch.randint(0, n, (min(1024, n),), device=device)
        loss = F.cross_entropy(probe(x_train[idx]), y_train[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = probe(x_test.to(device)).argmax(dim=-1)
        return float((pred.cpu() == y_test).float().mean().item())


def _label_tensor(nodes: list[dict[str, Any]], attr: str, views: int) -> torch.Tensor:
    values = ATTR_VALUES[attr]
    lookup = {v: i for i, v in enumerate(values)}
    return torch.tensor([lookup[n[attr]] for n in nodes for _ in range(views)], dtype=torch.long)


def _feature_diagnostics(
    data: DialogueData,
    encoder: Encoder,
    split: str,
    device: torch.device,
    amp: bool,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Geometry before/after the projector and projector train-vs-eval drift.

    Only spoken-dialogue views are encoded. The second projection call uses
    the same API with `batch_stats=True`; with the LayerNorm projector this is
    a deterministic identity check against eval-mode projection.
    """
    node_ids = data.by_split[split]
    seqs = [data.view_ids[nid][view_idx] for nid in node_ids for view_idx in range(1, data.num_views)]
    encoder.eval()
    pre_chunks, post_chunks, batch_chunks = [], [], []
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start : start + batch_size]
        ids, mask = pad_encoded(chunk, data.tokenizer.pad_id, device)
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                h, _ = encoder.forward_features(ids, mask)
            h = h.float()
            # Compare the two projector paths on identical fp32 pre-projector
            # states so the drift metric is not polluted by autocast rounding.
            z = encoder.projector(h)
            z_batch_stats = encoder.projector(h, batch_stats=True)
        pre_chunks.append(h.cpu())
        post_chunks.append(z.cpu())
        batch_chunks.append(z_batch_stats.cpu())
    pre = torch.cat(pre_chunks)
    post = torch.cat(post_chunks)
    batch = torch.cat(batch_chunks)
    cos = F.cosine_similarity(post, batch, dim=-1)
    rel_l2 = (post - batch).norm(dim=-1) / post.norm(dim=-1).clamp_min(1e-9)
    return {
        "n_vectors": int(post.shape[0]),
        "pre_projector_geometry": geometry_report(pre),
        "post_projector_geometry": geometry_report(post),
        "projector_batch_stats_geometry": geometry_report(batch),
        "projector_drift": {
            "mean_cosine_eval_vs_batch_stats": float(cos.mean().item()),
            "min_cosine_eval_vs_batch_stats": float(cos.min().item()),
            "mean_relative_l2_eval_vs_batch_stats": float(rel_l2.mean().item()),
            "rank_ratio_batch_stats_over_eval": float(geometry_report(batch)["rank_fraction"] / max(geometry_report(post)["rank_fraction"], 1e-12)),
        },
    }


def evaluate_stage1(
    data: DialogueData,
    cache: dict[str, torch.Tensor],
    run_dir: Path,
    device: torch.device,
    encoder: Encoder,
    amp: bool,
    split: str = "test",
) -> dict[str, Any]:
    state = cache["state_latents"]  # [N, V, D]
    dg = data.num_dialogue_views
    train_ids = data.by_split["train"]
    test_ids = data.by_split[split]
    # Evaluate only spoken-dialogue views. The state card is a training aid and
    # is never available as an inference-time input.
    z_train = state[train_ids][:, 1:, :].reshape(-1, state.shape[-1])
    z_test = state[test_ids][:, 1:, :].reshape(-1, state.shape[-1])
    geometry = geometry_report(z_test)

    # Nearest-neighbor retrieval among held-out dialogue views: do views of the
    # same node land nearest to one another?
    z_norm = F.normalize(z_test.float(), dim=-1)
    node_labels = torch.tensor([nid for nid in test_ids for _ in range(dg)])
    gram = z_norm @ z_norm.t()
    gram.fill_diagonal_(-2.0)
    nn_idx = gram.argmax(dim=-1)
    retrieval_top1 = float((node_labels[nn_idx] == node_labels).float().mean().item())
    retrieval_chance = (dg - 1) / max(1, len(node_labels) - 1)

    train_nodes = [data.nodes[i] for i in train_ids]
    test_nodes = [data.nodes[i] for i in test_ids]
    probes: dict[str, float] = {}
    for probe_idx, attr in enumerate(ATTR_VALUES):
        probes[attr] = _probe_accuracy(
            z_train,
            _label_tensor(train_nodes, attr, dg),
            z_test,
            _label_tensor(test_nodes, attr, dg),
            len(ATTR_VALUES[attr]),
            device,
            seed=100 + probe_idx,
        )

    # Template nuisance probe on dialogue views only.
    ty = torch.tensor([d["template_id"] for n in train_nodes for d in n["dialogue_views"]], dtype=torch.long)
    sy = torch.tensor([d["template_id"] for n in test_nodes for d in n["dialogue_views"]], dtype=torch.long)
    template_probe = _probe_accuracy(z_train, ty, z_test, sy, 4, device, seed=77)
    style_prior_acc = float(ty.bincount(minlength=4).max().item() / len(ty))

    # SIGReg on the held-out cloud, with a fixed generator for reporting.
    sig = SIGReg(256).to(device)(z_test.to(device), generator=torch.Generator(device=device).manual_seed(123)).item()
    mean_state_probe = sum(probes.values()) / len(probes)
    # Projector/backbone diagnostics (re-encode dialogue views with the actual
    # encoder so the pre-projector state can be inspected).
    test_diag = _feature_diagnostics(data, encoder, split, device, amp)
    val_diag = _feature_diagnostics(data, encoder, "val", device, amp)

    gates = {
        "effective_rank_at_least_0.5": bool(geometry["rank_fraction"] >= 0.5),
        "low_offdiag_cosine_below_0.25": bool(geometry["mean_offdiag_cosine"] < 0.25),
        "few_dead_dims_below_0.02": bool(geometry["fraction_dead_dims_lt_0.05"] <= 0.02),
        "view_retrieval_top1_at_least_0.5": bool(retrieval_top1 >= 0.5),
        "mean_state_probe_at_least_0.6": bool(mean_state_probe >= 0.6),
        "template_probe_below_0.5": bool(template_probe < 0.5),
    }
    return {
        "evaluated_split": split,
        "geometry": geometry,
        "sigreg": float(sig),
        "same_node_view_top1": retrieval_top1,
        "same_node_view_chance": retrieval_chance,
        "state_probes": probes,
        "mean_state_probe": mean_state_probe,
        "template_probe": template_probe,
        "template_prior_accuracy": style_prior_acc,
        "backbone_pre_projector_test": test_diag["pre_projector_geometry"],
        "projector_post_test": test_diag["post_projector_geometry"],
        "projector_batch_stats_test": test_diag["projector_batch_stats_geometry"],
        "backbone_pre_projector_val": val_diag["pre_projector_geometry"],
        "projector_post_val": val_diag["post_projector_geometry"],
        "projector_batch_stats_val": val_diag["projector_batch_stats_geometry"],
        "projector_drift_val": val_diag["projector_drift"],
        "gates": gates,
        "all_pass": bool(all(gates.values())),
    }


def _stage2_predictions(data: DialogueData, cache: dict[str, torch.Tensor], predictor: Predictor, split: str, device: torch.device) -> dict[str, Any]:
    groups = data.groups[split]
    z_hs, z_as, z_ts, ids = [], [], [], []
    for group in groups:
        for e in group:
            edge = data.edges[e]
            # One spoken history view, never the state-card shortcut.
            z_hs.append(cache["state_latents"][edge["context_id"], 1])
            z_as.append(cache["action_latents"][e, 1])
            z_ts.append(cache["state_latents"][edge["target_id"]].mean(dim=0))
            ids.append(e)
    z_h = torch.stack(z_hs).to(device)
    z_a = torch.stack(z_as).to(device)
    z_t = torch.stack(z_ts).to(device)
    with torch.no_grad():
        pred = predictor(z_h, z_a).float()
    return {"pred": pred.cpu(), "z_h": z_h.cpu(), "z_a": z_a.cpu(), "z_t": z_t.cpu(), "ids": ids, "n_groups": len(groups)}


def _group_accuracy(pred: torch.Tensor, target: torch.Tensor, n_groups: int) -> float:
    # pred/target: [G*5, D], edges ordered 5 per group.
    pred = pred.view(n_groups, 5, -1)
    target = target.view(n_groups, 5, -1)
    dist = ((pred[:, :, None, :] - target[:, None, :, :]) ** 2).mean(dim=-1)  # [G, 5, 5]
    correct = dist.argmin(dim=-1).eq(torch.arange(5)[None, :]).float().mean().item()
    return float(correct)


def evaluate_stage2(
    data: DialogueData,
    cache: dict[str, torch.Tensor],
    predictor: Predictor,
    run_dir: Path,
    device: torch.device,
    sigreg_scale_by_n: bool = False,
    sigreg_weight: float = 1.0,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        r = _stage2_predictions(data, cache, predictor, split, device)
        pred, z_t, z_h, z_a = r["pred"], r["z_t"], r["z_h"], r["z_a"]
        mse = ((pred - z_t) ** 2).mean().item()
        mse_nochange = ((z_h - z_t) ** 2).mean().item()
        mean_target = z_t.mean(dim=0, keepdim=True)
        mse_mean = ((mean_target - z_t) ** 2).mean().item()
        cos = F.cosine_similarity(pred, z_t, dim=-1).mean().item()
        acc = _group_accuracy(pred, z_t, r["n_groups"])
        # Counterfactual swap: rotate action latents within each five-action group.
        z_a_swap = z_a.view(r["n_groups"], 5, -1).roll(shifts=1, dims=1).reshape_as(z_a)
        with torch.no_grad():
            pred_swap = predictor(z_h.to(device), z_a_swap.to(device)).float().cpu()
        acc_swap = _group_accuracy(pred_swap, z_t, r["n_groups"])
        if sigreg_weight > 0:
            sig = SIGReg(256, scale_by_n=sigreg_scale_by_n).to(device)(
                pred.to(device), generator=torch.Generator(device=device).manual_seed(321)
            ).item()
        else:
            sig = None
        geom = geometry_report(pred)
        target_rank = rank_fraction(z_t)
        rank_retention = geom["rank_fraction"] / max(target_rank, 1e-9)
        out[split] = {
            "mse": mse,
            "mse_nochange_baseline": mse_nochange,
            "mse_mean_baseline": mse_mean,
            "r2_vs_mean": 1.0 - mse / max(mse_mean, 1e-12),
            "r2_vs_nochange": 1.0 - mse / max(mse_nochange, 1e-12),
            "cosine": cos,
            "five_way_action_accuracy": acc,
            "five_way_shuffled_action_accuracy": acc_swap,
            "five_way_chance": 0.2,
            "sigreg": None if sig is None else float(sig),
            "sigreg_weight": sigreg_weight,
            "geometry": geom,
            "target_rank_fraction": target_rank,
            "predicted_rank_retention": rank_retention,
            "residual_std_per_coord": math.sqrt(mse),
        }
    t = out["test"]
    v = out["val"]
    gates = {
        "test_r2_vs_mean_above_0.2": bool(t["r2_vs_mean"] > 0.2),
        "test_five_way_above_0.5": bool(t["five_way_action_accuracy"] > 0.5),
        "action_swap_drop_above_0.15": bool(t["five_way_action_accuracy"] - t["five_way_shuffled_action_accuracy"] > 0.15),
        "predicted_rank_retains_70pct_of_target_rank": bool(t["predicted_rank_retention"] >= 0.7),
        "validation_noise_std_close_to_test": bool(abs(v["residual_std_per_coord"] - t["residual_std_per_coord"]) < 0.25 * max(v["residual_std_per_coord"], 1e-6) + 0.02),
    }
    out["gates"] = gates
    out["all_pass"] = bool(all(gates.values()))
    return out


def _decode_batches(
    decoder: Decoder,
    z: torch.Tensor,
    style: torch.Tensor,
    tokenizer: WordTokenizer,
    max_new_tokens: int,
    device: torch.device,
    amp: bool,
    batch_size: int = 128,
    greedy: bool = True,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> list[str]:
    texts: list[str] = []
    for start in range(0, z.shape[0], batch_size):
        zb = z[start : start + batch_size].to(device)
        sb = style[start : start + batch_size].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            ids = decoder.generate(
                zb,
                sb,
                tokenizer.bos_id,
                tokenizer.eos_id,
                max_new_tokens=max_new_tokens,
                greedy=greedy,
                temperature=temperature,
                top_k=0,
                generator=generator,
            )
        texts.extend(tokenizer.decode(row) for row in ids)
    return texts


def evaluate_stage3(
    data: DialogueData,
    cache: dict[str, torch.Tensor],
    predictor: Predictor,
    decoder: Decoder,
    run_dir: Path,
    device: torch.device,
    amp: bool,
) -> dict[str, Any]:
    split = "test"
    groups = data.groups[split]
    edge_ids = [e for group in groups for e in group]
    target_ids = [data.edges[e]["target_id"] for e in edge_ids]
    context_ids = [data.edges[e]["context_id"] for e in edge_ids]
    style_ids = torch.tensor([STYLE_TO_ID[data.nodes[t]["actor"]] for t in target_ids], dtype=torch.long)

    z_true = torch.stack([cache["state_latents"][t].mean(dim=0) for t in target_ids])
    z_h = torch.stack([cache["state_latents"][c, 1] for c in context_ids]).to(device)
    z_a = torch.stack([cache["action_latents"][e, 1] for e in edge_ids]).to(device)
    with torch.no_grad():
        z_pred = predictor(z_h, z_a).float().cpu()
    # Counterfactual-branch shuffle: take the next five-action group and rotate
    # its actions by two. A latent from the same history would leave place and
    # keepsake intact, so the control must cross to a different history.
    n_groups = len(groups)
    z_shuffled = z_true.view(n_groups, 5, -1).roll(shifts=1, dims=0).roll(shifts=2, dims=1).reshape_as(z_true)
    z_zero = torch.zeros_like(z_true)

    max_new = data.cfg.max_target_len - 1
    results: dict[str, Any] = {}
    generations: dict[str, list[str]] = {}
    for name, z in (
        ("oracle", z_true),
        ("predicted", z_pred),
        ("shuffled_latent", z_shuffled),
        ("zero_latent", z_zero),
    ):
        texts = _decode_batches(decoder, z, style_ids, data.tokenizer, max_new, device, amp)
        generations[name] = texts
        rows = [score_generation(t, data.nodes[target_id]) for t, target_id in zip(texts, target_ids)]
        results[name] = aggregate_scores(rows)

    # Noise sweep on the true latent, calibrated by the validation residual.
    noise_std = float(cache["noise_std"].item())
    gen = torch.Generator(device="cpu").manual_seed(999)
    noise_report: dict[str, Any] = {}
    for scale in (0.5, 1.0, 2.0):
        z_noisy = z_true + torch.randn(z_true.shape, generator=gen) * noise_std * scale
        texts = _decode_batches(decoder, z_noisy, style_ids, data.tokenizer, max_new, device, amp)
        rows = [score_generation(t, data.nodes[target_id]) for t, target_id in zip(texts, target_ids)]
        noise_report[str(scale)] = aggregate_scores(rows)

    # Surface diversity: sample several realizations from the same noiseless z.
    n_div = min(128, len(target_ids))
    z_div = z_true[:n_div].repeat_interleave(4, dim=0)
    style_div = style_ids[:n_div].repeat_interleave(4)
    div_gen = torch.Generator(device=device).manual_seed(4242)
    div_texts = _decode_batches(
        decoder, z_div, style_div, data.tokenizer, max_new, device, amp,
        greedy=False, temperature=0.9, generator=div_gen,
    )
    unique_ratio = len(set(div_texts)) / max(1, len(div_texts))
    consistent_groups = 0
    correct_groups = 0
    for i in range(n_div):
        rows = [score_generation(t, data.nodes[target_ids[i]]) for t in div_texts[i * 4 : (i + 1) * 4]]
        keys = {(r["place"], r["keepsake"], r["move"]) for r in rows}
        if len(keys) == 1:
            consistent_groups += 1
        if all(r["joint"] for r in rows):
            correct_groups += 1
    diversity = {
        "samples": len(div_texts),
        "unique_exact_ratio": unique_ratio,
        "same_semantics_across_4_samples_ratio": consistent_groups / max(1, n_div),
        "all_4_samples_correct_ratio": correct_groups / max(1, n_div),
    }

    o, p, sh, zr = (results[k]["joint"] for k in ("oracle", "predicted", "shuffled_latent", "zero_latent"))
    gates = {
        "oracle_joint_at_least_0.7": bool(o >= 0.7),
        "predicted_joint_at_least_0.5": bool(p >= 0.5),
        "predicted_retains_75pct_of_oracle": bool(p >= 0.75 * max(o, 1e-9)),
        "shuffled_latent_at_most_0.05": bool(sh <= 0.05),
        "zero_latent_at_most_0.05": bool(zr <= 0.05),
        "sampled_outputs_diverse_at_least_0.05": bool(unique_ratio >= 0.05),
        "sampled_semantics_mostly_consistent_at_least_0.5": bool(diversity["same_semantics_across_4_samples_ratio"] >= 0.5),
    }
    return {
        "n_edges": len(edge_ids),
        "noise_std_used_for_training": noise_std,
        "generations": generations,
        "results": results,
        "noise_sweep": noise_report,
        "diversity": diversity,
        "gates": gates,
        "all_pass": bool(all(gates.values())),
    }


def print_summary(name: str, report: dict[str, Any]) -> None:
    print(f"\n=== {name} gates ===")
    for k, v in report["gates"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    print(f"  all_pass={report['all_pass']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the three tiny Text-JEPA stages")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument(
        "--decoder-file",
        default="decoder.pt",
        help="decoder checkpoint to evaluate; decoder_predft.pt writes stage3b_eval.json",
    )
    args = parser.parse_args()

    device = _device(args.device)
    amp = bool(not args.no_amp and device.type == "cuda" and torch.cuda.is_bf16_supported())
    cfg = RunConfig.load(args.run / "config.json")
    tokenizer = WordTokenizer.load(args.run / "tokenizer.json")
    data = DialogueData(args.data, cfg.model, tokenizer)
    encoder, predictor, decoder, cache = _load_models(args.run, cfg, data, device, decoder_file=args.decoder_file)
    print(f"device={device} decoder_file={args.decoder_file} parameters={ { 'encoder': count_parameters(encoder), 'predictor': count_parameters(predictor), 'decoder': count_parameters(decoder), 'total': count_parameters(encoder)+count_parameters(predictor)+count_parameters(decoder) } }")

    s1 = evaluate_stage1(data, cache, args.run, device, encoder, amp)
    (args.run / "stage1_eval.json").write_text(json.dumps(s1, indent=2))
    print_summary("stage1 encoder", s1)
    print("  geometry:", {k: round(v, 4) if isinstance(v, float) else v for k, v in s1["geometry"].items()})
    print("  probes:", {k: round(v, 3) for k, v in s1["state_probes"].items()}, "template=", round(s1["template_probe"], 3))
    print("  pre-projector test rank:", round(s1["backbone_pre_projector_test"]["rank_fraction"], 4), "post:", round(s1["projector_post_test"]["rank_fraction"], 4), "train/eval projection val:", round(s1["projector_batch_stats_val"]["rank_fraction"], 4))
    print("  projector drift val:", {k: round(v, 4) for k, v in s1["projector_drift_val"].items()})

    s2 = evaluate_stage2(data, cache, predictor, args.run, device, sigreg_scale_by_n=cfg.stage2.sigreg_scale_by_n, sigreg_weight=cfg.stage2.sigreg_weight)
    (args.run / "stage2_eval.json").write_text(json.dumps(s2, indent=2))
    print_summary("stage2 predictor", s2)
    for split in ("val", "test"):
        r = s2[split]
        print(f"  {split}: R2mean={r['r2_vs_mean']:.3f} R2nochange={r['r2_vs_nochange']:.3f} cos={r['cosine']:.3f} 5way={r['five_way_action_accuracy']:.3f} swapped={r['five_way_shuffled_action_accuracy']:.3f} rank={r['geometry']['rank_fraction']:.3f}")

    s3 = evaluate_stage3(data, cache, predictor, decoder, args.run, device, amp)
    # Keep the JSON compact: sample generations are stored as a short preview.
    preview = {k: v[:8] for k, v in s3["generations"].items()}
    report = {k: v for k, v in s3.items() if k != "generations"}
    report["generation_previews"] = preview
    is_predft = args.decoder_file != "decoder.pt"
    stage3_report_path = args.run / ("stage3b_eval.json" if is_predft else "stage3_eval.json")
    summary_path = args.run / ("eval_summary_stage3b.json" if is_predft else "eval_summary.json")
    stage3_report_path.write_text(json.dumps(report, indent=2))
    print_summary(f"stage3 decoder ({args.decoder_file})", s3)
    for k in ("oracle", "predicted", "shuffled_latent", "zero_latent"):
        r = s3["results"][k]
        print(f"  {k}: joint={r['joint']:.3f} place={r['place']:.3f} keepsake={r['keepsake']:.3f} move={r['move']:.3f}")
    print("  noise sweep:", {k: round(v["joint"], 3) for k, v in s3["noise_sweep"].items()})
    print("  diversity:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in s3["diversity"].items()})
    print("\nExample predicted decode:", s3["generations"]["predicted"][0] if s3["generations"]["predicted"] else "")

    summary = {"stage1": s1["all_pass"], "stage2": s2["all_pass"], "stage3": s3["all_pass"], "all_pass": bool(s1["all_pass"] and s2["all_pass"] and s3["all_pass"])}
    summary_path.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
