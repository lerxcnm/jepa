"""Stage 1 validation-only check (never touches the test split)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .config import RunConfig
from .data import DialogueData, encode_views
from .evaluate import evaluate_stage1
from .model import Encoder
from .tokenizer import WordTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Stage 1 geometry/retrieval on validation only")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    cfg = RunConfig.load(args.run / "config.json")
    tokenizer = WordTokenizer.load(args.run / "tokenizer.json")
    data = DialogueData(args.data, cfg.model, tokenizer)
    encoder = Encoder(cfg.model).to(device)
    encoder.load_state_dict(torch.load(args.run / "encoder.pt", map_location=device, weights_only=True))
    encoder.eval()

    flat = [seq for node_views in data.view_ids for seq in node_views]
    z = encode_views(encoder, flat, tokenizer, 64, device, use_amp=amp).view(len(data.nodes), data.num_views, cfg.model.state_dim)
    report = evaluate_stage1(data, {"state_latents": z}, args.run, device, encoder, amp, split="val")
    (args.run / "stage1_val_eval.json").write_text(json.dumps(report, indent=2))

    print(f"split=val rank_fraction={report['geometry']['rank_fraction']:.4f} "
          f"retrieval_top1={report['same_node_view_top1']:.4f} mean_probe={report['mean_state_probe']:.4f} "
          f"template_probe={report['template_probe']:.4f}")
    print(f"backbone_pre_rank={report['backbone_pre_projector_test']['rank_fraction']:.4f} "
          f"post_rank={report['projector_post_test']['rank_fraction']:.4f} "
          f"drift={report['projector_drift_val']}")
    print("probes=", {k: round(v, 3) for k, v in report["state_probes"].items()})
    for key, value in report["gates"].items():
        print(f"  {'PASS' if value else 'FAIL'}  {key}")
    print("all_pass=", report["all_pass"])


if __name__ == "__main__":
    main()
