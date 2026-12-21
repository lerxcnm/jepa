"""Phase 3a checkpoint check: NPCv2 val NLL for oracle/shuffled/zero + 5 examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .real_data import read_jsonl
from .real_eval import _perm, _safe_text
from .real_model import RealVQModel
from .real_mouth import LLM_NAME, SmolMouth, encode_llm_targets
from .config import ModelConfig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/real"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--latent-dir", type=Path, default=Path("data/real/latents"))
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=99)
    p.add_argument("--eval-samples", type=int, default=300)
    p.add_argument("--nll-batch", type=int, default=16)
    args = p.parse_args()
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    run = Path(args.run)
    rec = read_jsonl(Path(args.data) / "npc_val_views.jsonl")
    cache = torch.load(Path(args.latent_dir) / "val.pt", map_location="cpu", weights_only=False)
    n = len(rec)
    cfg = ModelConfig(**json.loads((run / "model_config.json").read_text()))
    s2 = json.loads((run / "stage2_metrics.json").read_text())["config"]
    vq = RealVQModel(cfg, num_codes=int(s2["num_codes"]), max_history=int(s2["history"]), predictor_dim=int(s2["predictor_dim"])).to(device)
    vq.load_state_dict(torch.load(run / "vq.pt", map_location=device, weights_only=True))
    vq.eval()
    ztrue = cache["target_mean"].float()
    pred = []
    with torch.no_grad():
        for s in range(0, n, 512):
            sl = slice(s, min(s + 512, n))
            zp, zn = cache["z_prev"][sl].float().to(device), ztrue[sl].to(device)
            h = vq.idm(zp, zn)
            k = torch.cdist(h, vq.codebook, p=2).square().argmin(dim=-1)
            pr = vq.predictor(cache["hist_latents"][sl].to(device), cache["hist_roles"][sl].to(device), cache["hist_valid"][sl].to(device), vq.codebook[k]).float().cpu()
            pred.append(pr)
    pred = torch.cat(pred)
    zero = torch.zeros_like(ztrue)
    shuffled = ztrue[_perm(n, args.seed + 2)]
    modes = {"oracle": ztrue, "predicted": pred, "shuffled_latent": shuffled, "zero_latent": zero}
    mcfg = json.loads((run / "smol_metrics.json").read_text())
    n_prefix = int(mcfg["config"]["n_prefix"])
    mouth = SmolMouth(state_dim=cfg.state_dim, n_prefix=n_prefix).to(device)
    ck = torch.load(run / "smol_decoder.pt", map_location=device, weights_only=False)
    mouth.llm.load_state_dict(ck["llm"])
    mouth.projector.load_state_dict(ck["projector"])
    mouth.eval()
    mouth.to(dtype=torch.bfloat16)
    for q in mouth.parameters():
        q.requires_grad_(False)
    tids = encode_llm_targets(rec, tok, 160)
    nll = {name: mouth.nll(z, tids, tok, device, batch_size=args.nll_batch) for name, z in modes.items()}
    print("PHASE3A VAL NLL:", json.dumps(nll, indent=2), flush=True)
    print(f"gaps: zero-oracle={nll['zero_latent']['token_nll']-nll['oracle']['token_nll']:.4f}, shuffled-oracle={nll['shuffled_latent']['token_nll']-nll['oracle']['token_nll']:.4f}, predicted-oracle={nll['predicted']['token_nll']-nll['oracle']['token_nll']:.4f}")
    # five safe examples, sampled decode (temp .8, top-p .9, rep 1.15)
    idxs = []
    for i in range(min(args.eval_samples, n)):
        if _safe_text(rec[i]["target"]) and _safe_text(rec[i]["system"]):
            idxs.append(i)
        if len(idxs) >= 5:
            break
    if not idxs:
        idxs = list(range(5))
    g = torch.Generator(device=device).manual_seed(args.seed)
    def dec(zlist):
        ids = mouth.generate(zlist.to(device), tok.eos_token_id, 100, do_sample=True, temperature=0.8, top_p=0.9, repetition_penalty=1.15, generator=g)
        return tok.batch_decode(ids, skip_special_tokens=True)
    texts_or = dec(ztrue[idxs])
    texts_pr = dec(pred[idxs])
    examples = []
    for j, i in enumerate(idxs):
        r = rec[i]
        ex = {"index": i,
              "context": [{"role": h["role"], "text": h["text"][:300]} for h in r["history"][-2:]],
              "target": r["target"],
              "oracle_decode": texts_or[j],
              "predicted_decode": texts_pr[j]}
        examples.append(ex)
        print(f"[{j+1}] target={r['target'][:250]}")
        print("   oracle:", texts_or[j][:400])
        print("   pred  :", texts_pr[j][:400])
    (run / "p3a_check.json").write_text(json.dumps({"nll": nll, "gaps": {
        "zero_minus_oracle": nll["zero_latent"]["token_nll"] - nll["oracle"]["token_nll"],
        "shuffled_minus_oracle": nll["shuffled_latent"]["token_nll"] - nll["oracle"]["token_nll"],
        "predicted_minus_oracle": nll["predicted"]["token_nll"] - nll["oracle"]["token_nll"]}, "examples": examples}, indent=2))


if __name__ == "__main__":
    main()
