# Tiny Text-JEPA prototype

A minimal, single-GPU prototype for testing one narrow question:

> Can a tiny encoder predict the next **dialogue state** in latent space, and can a separately trained decoder verbalize that predicted state without becoming the world model?

This is a research sanity-check repository, not a roleplay product and not a language model. It implements a controlled synthetic world so the representation, predictor, and decoder can be tested separately before touching natural roleplay data.

## What is implemented

- **Synthetic branching dialogue world** (`src/tiny_jepa/world.py`)
  - State factors: scene, keepsake, speaker/listener, trust, mood, promise, last move.
  - Deterministic transitions for five moves: `ask`, `reassure`, `tease`, `refuse`, `reveal`.
  - Every context has **five candidate actions** (counterfactual branches).
  - Every state has independent surface **views**: one semantic state card and four independently worded transcripts.
  - Train/val/test split by unseen `(place, keepsake)` conjunctions; all individual words are in training.
- **Good-view encoder** (`Encoder`)
  - Trained with one of two good-view objectives: convex LeJEPA `(1-λ)·view-mean invariance + λ·SIGReg`, or the current fallback **multi-positive InfoNCE** on L2-normalized 64-D outputs (`τ=0.10`). InfoNCE uses the other views of the same node as positives and all views of the other nodes as negatives.
  - Projector is `Linear → LayerNorm → GELU → Linear → LayerNorm(64, elementwise_affine=False)`. The final optional L2 normalization is enabled only for the InfoNCE run. No BatchNorm is used; projector train/eval behavior is identical both before and after the final per-sample output LayerNorm.
  - No EMA teacher, no stop-gradient, gradient clipping at 1.0.
  - Stage 1 writes a validation objective each epoch, selects the best validation checkpoint, and `tiny_jepa.stage1_check` reports validation-only geometry/retrieval before any test use.
  - Current final run (`runs/optionB_infonce`): latent 64, effective batch 256 (64 nodes × 4 views), InfoNCE τ=0.10, lr 5e-4, 24 epochs, encoder gradient checkpointing. Historical SIGReg runs used the same architecture with the projector variants described below.
- **Action-conditioned predictor** (`Predictor`)
  - Inputs: `z_h` (history state) and `z_a = E(context dialogue view + candidate action)`.
  - Smooth-L1 prediction target: canonical latent of the resulting next state (mean of its views).
  - Baseline used per-slice SIGReg at weight 1.0 and 256 projections over 200 candidate-action predictions per batch. The follow-up sets **SIGReg weight to 0** (no regularization term): once the encoder is frozen, the target space cannot collapse, and the ablation tests whether pushing predictions toward isotropy forced them off the encoder manifold.
  - Encoder is frozen during these stages; a state card is never used as predictor context.
- **Diagnostics** (`evaluate.py`)
  - Effective rank before and after the projector, on test dialogue views.
  - Eval-mode vs train-mode projection representations on validation (`cosine`, relative L2, rank ratio); with LayerNorm this is exactly 1.0 / 0.0.
- **Decoupled text decoder** (`Decoder`)
  - Cross-attends only to memory built from the latent plus a character style embedding.
  - Sees no dialogue history, no action text, and no predictor hidden state.
  - Trained after the world model with the encoder/predictor frozen; latent noise is calibrated to validation predictor error.
- **Readout controls** (`src/tiny_jepa/evaluate.py`)
  - True-latent oracle decode.
  - Predicted-latent decode.
  - Shuffled-latent and zero-latent decode.
  - Noise sweep, sampled diversity, linear state probes, nuisance-template probe, counterfactual action-swap accuracy.

## Explicit non-goals / constraints

- No MoE, diffusion, retrieval, adapters, LoRA routing, fast weights, or test-time training.
- No decoder gradient into the world model.
- No multi-step latent search. Only one-step transition prediction.
- Latent distance to a goal is **not** used as a success metric (predictive ambiguity underdetermines latent geometry).
- The predictor requires a selected move at inference. It is a transition model, not an action policy.

## Not in this first pass

- The joint encoder+predictor LR-JEPA-style training run. The frozen three-stage split is the first diagnostic; if it fails, that does not rule out joint training.
- Natural roleplay data, BPE tokenization, and view annotation.
- Trimming/masking augmentations from the good-view paper. The first synthetic run uses independent state cards and dialogue renderings without corrupting them.
- Multi-step rollouts, search, or any policy for choosing the next move.

## Parameters

At the paper-scale shape (`d_model=512`, encoder 8 layers, predictor 4 layers, decoder 10 layers, 32k vocabulary), the three modules total **105.1M parameters** with a 256-d latent and **101.5M** with the final 64-d latent. `tests/test_core.py` asserts a default configuration stays below 150M.

The synthetic corpus uses a 142-token word-level vocabulary, so actual embedding tables are tiny. The baseline `d=256` run is **71.7M parameters**; the final `d=64` run is **68.1M** (encoder 25.65M, predictor 0.20M, decoder 42.23M). A production prototype with a BPE tokenizer would be around the 100M range.

## Setup

```bash
python -m pip install -e .        # PyTorch is the only runtime dependency
# or run from the repo with: PYTHONPATH=src
```

Tested with an RTX 3080 10GB, PyTorch 2.15, Python 3.14.

## Reproduce

```bash
# Current code, best run (Option B): d=64, B=256, zero BatchNorm, multi-positive
# InfoNCE on L2-normalized outputs, Stage 2 SIGReg off, seed/split 2029.
PYTHONPATH=src python -m tiny_jepa.generate \
  --out data/synthetic_seed2029 --train-roots 1200 --val-roots 120 --test-roots 120 \
  --dialogue-views 4 --seed 2029 --split-seed 2029
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src python -m tiny_jepa.train \
  --data data/synthetic_seed2029 --run runs/optionB_infonce \
  --config configs/optionB_d64_infonce.json --stage all --device cuda
```

For the Option A check, use `configs/optionA_d64_outln.json` and run only `--stage 1` followed by `python -m tiny_jepa.stage1_check`. For the conditional predicted-latent readout fine-tune, run `--stage 3b` on an existing run, then `python -m tiny_jepa.evaluate ... --decoder-file decoder_predft.pt`; it writes `stage3b_eval.json` separately. Earlier configs describe historical projector variants (BatchNorm, unnormalized LayerNorm-only) that are no longer reproduced by current code and are kept for the diagnostic record.

Run stages separately by replacing `--stage all` with `--stage 1`, `--stage 2`, then `--stage 3`, followed by `python -m tiny_jepa.evaluate --data ... --run ... --device cuda`.

Outputs in the run directory: `encoder.pt`, `predictor.pt`, `decoder.pt`, `stage2_cache.pt`, per-stage metrics, and `stage{1,2,3}_eval.json`. Nothing from the decoder is used to update the encoder or predictor.

## Data format

The generated corpus has three files:

- `nodes.jsonl`: one JSON object per dialogue state. It stores semantic labels (`place`, `keepsake`, `actor`, `trust`, `mood`, `promise`, `move`), `views` (one state card followed by four complete transcript renderings), and `dialogue_views` (the full transcript, the final spoken line, and the target template id for each rendering).
- `edges.jsonl`: five candidate transitions per context node, each with `context_id`, `target_id`, `actor`, `move`, and `action_text`. Predictor inputs append `action_text` to the context view.
- `tokenizer.json`: the word-level vocabulary built from the world's complete template universe.

Each root context has five successor nodes, so every context supplies executed-and-counterfactual action coverage in the same batch. The state card is only ever an encoder view, never a decoder target. For a natural roleplay corpus, the scarce annotations are independent observations of the same state (paraphrase clusters, state cards, or same-beat responses) and action/move labels.

## SIGReg note

`src/tiny_jepa/sigreg.py` implements the Epps-Pulley statistic from the LeJEPA reference: random unit directions on the sphere, 17-point quadrature over `[0, 3]`, and the Gaussian window. It has two scalings because the trade-off weight is not portable between them:

- **Batch-scaled (`×N`)**: the form in LeJEPA's minimal reference and `stable_pretraining`. Used in Stage 1 with the convex loss, `λ=0.25`.
- **Per-slice (no `×N`)**: a form also present in the LeJEPA package's univariate test. Used in the predictor ablation with additive `smooth_l1 + 1.0·SIGReg`. With the `×N` statistic at 200 predictions, `λ=1` made SIGReg about 7× larger than mean smooth-L1 and the predictor did not learn at all despite 80 epochs. At batch 200 the unscaled magnitude is around 0.03, versus smooth-L1 around 0.18, so λ=1 is comparable to the prediction term.
- **Disabled**: the final predictor run sets `sigreg_weight=0.0` after Ablation 1 showed that removing predictor SIGReg did not close the readout gap.

These λ values must not be read as a single comparable hyperparameter across different statistic normalisations, and `λ=0` means the term is absent entirely.

Two more empirical facts from the baseline:

- In the baseline, LeJEPA's BatchNorm projection head was essential for semantic learning. Without any projector, the encoder either collapsed to a line (`λ=0.05`, rank fraction 0.019) or kept some rank but failed every state probe (`λ=0.5`, mean probe 0.30). That BatchNorm version was later removed because it hid a collapsed backbone and produced large train/eval drift; see the final LayerNorm run below.
- A Stage 1 batch of 64 embeddings caps the rank SIGReg can see at 63 in a 256-d space. Raising the effective batch to 160 and using gradient checkpointing was necessary to make the rank test meaningful. Even with 256 in the `d=64` follow-up, the final encoder did not reach the rank gate.

## Gates: what would count as evidence

**Stage 1 encoder** (`stage1_eval.json`)

- Effective rank fraction >= 0.5 and few dead dimensions.
- Mean off-diagonal cosine near zero.
- Same-node dialogue views retrieve each other (top-1 >= 0.5).
- Linear probes recover state attributes; a nuisance probe for the last-turn wording template stays below 0.5.

**Stage 2 predictor** (`stage2_eval.json`)

- Beats the mean-target and no-change baselines in latent MSE (`R² > 0.2`).
- Five-way candidate-action matching above 0.5 (chance 0.2).
- Rotating action representations within a history drops matching by more than 0.15.
- Predictions retain >= 70% of the target latent cloud's effective rank. An absolute 0.5 rank gate is wrong once the target encoder itself has lower rank: the predictor cannot create dimensions its frozen target does not use.

These are sanity thresholds, not proof of a world model.

**Stage 3 decoder / readout** (`stage3_eval.json`)

- Decode from true target latent recovers place, keepsake, and move (joint >= 0.7).
- Decode from predicted latent retains >= 0.5 joint and >= 75% of oracle.
- Shuffled-latent and zero-latent controls collapse to <= 0.05.
- Samples from one latent stay semantically consistent while wording varies.

The shuffled control must move to a **different history**, not just another action of the same history; otherwise place and keepsake correctly survive the shuffle and the control is too weak. If the shuffled-latent control does not collapse, the decoder is using priors/style instead of the predicted state: that is a failed result, not a model to tune around.

## Results from the included prototype run

Run: `runs/prototype` (git-ignored, generated on the local RTX 3080). These are exploratory numbers: the test split was consulted while debugging the Stage 1 geometry and loss scaling, so it is not a pristine held-out estimate.

| Gate | Result | Key numbers |
|---|---|---|
| Stage 1 geometry | **FAIL** | rank fraction **0.113** vs 0.889 Gaussian reference; mean off-diagonal cosine 0.0009; zero dead dims |
| Stage 1 views | **FAIL** | same-node retrieval **0.276** (chance 0.001); template nuisance probe **0.391** (prior 0.25) |
| Stage 1 state probes | PASS | mean 0.748: place 0.936, keepsake 0.948, actor 0.802, trust 0.642, mood 0.653, promise 0.660, move 0.595 |
| Stage 2 prediction | **PASS** | test R² vs mean 0.677, vs no-change 0.647; cosine 0.852 |
| Stage 2 actions | **PASS** | five-way matching **0.627** vs 0.123 after action swap (chance 0.20) |
| Stage 2 predicted rank | **PASS (relative)** | predicted rank 0.085 vs target cloud 0.074 (115% retention; both low) |
| Stage 3 oracle readout | **FAIL** | joint **0.682** (threshold 0.70); place 0.888, keepsake 0.960, move 0.800 |
| Stage 3 predicted readout | **FAIL** | joint **0.338** (threshold 0.50, 50% of oracle); place 0.712, keepsake 0.793, move 0.625 |
| Stage 3 controls | PASS | shuffled-latent joint **0.005**, zero-latent joint **0.000** |
| Stage 3 noise / diversity | PASS | true-latent joint 0.622 at 1× calibrated noise; 56% unique sampled outputs, 79% same-semantics consistency across four samples |

**Interpretation.** The experiment supports the decoupling pattern only partially. A frozen low-rank representation can still encode the synthetic state linearly, and a small action-conditioned predictor can learn one-step transitions that beat strong baselines. A decoder that sees only the latent can verbalize a true state reasonably well, and it collapses when the latent is shuffled or zeroed, so it is reading the latent rather than acting as a free-running LM. But the full loop does not pass: the encoder is dimensionally collapsed, the decoder is below the oracle threshold, and predicted-latent readout is only about half the oracle. The large gap between true-latent + isotropic noise (0.622) and the actual predicted latent (0.338) also shows that predictor errors are structured, not merely Gaussian noise around the target.

The failed attempts are kept under `runs/attempt_*` for inspection (raw linear readout at λ=0.05/0.5, BatchNorm projector at λ=0.1/0.5, and the ×N-scaled predictor). They are not needed to reproduce the final result.

## Follow-up ablations

### Ablation 1: remove Stage 2 SIGReg on the existing `d=256` encoder

Run: `runs/ablation1_d256_nosig`, config `configs/ablation1_d256_nosig.json`, same data split (`data/synthetic`) as the baseline. Stage 1 was untouched; Stage 2 was retrained with `sigreg_weight=0.0`, then Stage 3 was retrained against the new predictor residual std (0.452).

| Metric | Baseline (λ_SIGReg=1) | No Stage 2 SIGReg | Change |
|---|---:|---:|---:|
| Predictor test R² vs mean | 0.677 | **0.723** | +0.046 |
| Predictor test R² vs no-change | 0.647 | **0.697** | +0.050 |
| Five-way action matching | 0.627 | 0.597 | −0.030 |
| Action-swap matching | 0.123 | 0.120 | — |
| Predictor residual std / coord | 0.474 | **0.440** | −0.035 |
| True-latent oracle joint | 0.682 | 0.653 | −0.029 |
| Predicted-latent joint | 0.338 | **0.345** | +0.007 |
| True latent + 1σ noise joint | 0.622 | 0.610 | −0.012 |
| Gap, predicted vs noisy oracle | 0.283 | **0.265** | −0.018 (~6% closed) |
| Shuffled-latent joint | 0.005 | 0.003 | — |

Disabling Stage 2 SIGReg improved the latent-regression R² and slightly reduced the predictor residual, but it **did not close the predicted-readout gap**: predicted joint rose by 0.007 while true-latent+noise decoding stayed ~0.61. The gap narrowed by only ~6%. Forcing predictor outputs toward isotropy was not the main reason predicted readout lagged.

### New diagnostics: pre-projector rank and BatchNorm drift

`evaluate.py` now reports the encoder backbone state **before** the projector and the projected latent, plus BatchNorm eval-vs-batch-stats drift on validation. For the original `d=256` encoder:

| Representation (test dialogue views) | Effective rank fraction | Mean off-diagonal cosine |
|---|---:|---:|
| Backbone before projector (`d=512`) | **0.0238** | 0.0010 |
| Projector output, eval/running stats (`d=256`) | 0.1132 | 0.0009 |
| Projector output, batch stats (`d=256`) | 0.1567 | −0.0001 |

On validation, eval-mode vs batch-stat projectors have mean per-vector cosine **0.663**, minimum cosine **0.279**, and mean relative L2 difference **0.803**. BatchNorm is therefore a large part of the latent geometry, and the backbone before it is much more collapsed than the final latent suggested. These diagnostics are reported, not added as gates; all prior gates remain unchanged.

### BatchNorm `d=64`, effective Stage 1 batch `B=256`, Stage 2 SIGReg off, fresh seed

Run: `runs/final_d64_b256`, generated from `data/synthetic_seed2027` with build seed 2027 and split seed 2027. The test conjunction split is different from the baseline. Stage 1 ran 24 epochs at 64 nodes × 4 views (`B=256 = 4d`, matched optimizer-step budget), `λ=0.25`, gradient checkpointing. Stage 2 used `λ=0`, 80 epochs. Stage 3 used 10 epochs. Parameters: **68.1M**.

| Gate / metric | Baseline `d=256` | Ablation 1 (`d=256`, Stage 2 λ=0) | Final `d=64`, fresh split |
|---|---:|---:|---:|
| Stage 1 effective rank fraction | 0.113 | 0.113 (unchanged encoder) | **0.439** (threshold 0.5) |
| Stage 1 same-node retrieval top-1 | 0.276 | 0.276 (unchanged) | **0.475** (threshold 0.5) |
| Stage 1 mean state probe | 0.748 | 0.748 | **0.807** |
| Stage 1 template probe | 0.391 | 0.391 | **0.407** (prior 0.25) |
| Predictor test R² vs mean | 0.677 | 0.723 | 0.677 |
| Predictor test R² vs no-change | 0.647 | 0.697 | **0.749** |
| Five-way action matching | 0.627 | 0.597 | **0.785** |
| Action-swap matching | 0.123 | 0.120 | **0.048** |
| Target rank fraction / predicted rank | 0.074 / 0.085 | — | 0.333 / 0.368 |
| Decoder oracle joint | 0.682 | 0.653 | **0.892** |
| Decoder predicted joint | 0.338 | 0.345 | **0.547** |
| Predicted / oracle | 0.496 | 0.528 | **0.613** (threshold 0.75) |
| Shuffled-latent joint | 0.005 | 0.003 | **0.000** |
| Zero-latent joint | 0.000 | 0.000 | 0.000 |
| True latent + 1σ noise joint | 0.622 | 0.610 | **0.685** |
| All gates | fail | fail | **fail** |

Stage-by-stage outcome on the fresh final split:

- **Stage 1 (fail):** rank fraction 0.439 vs 0.970 Gaussian reference; retrieval 0.475 vs 0.001 chance (a 456× chance lift, but still under the 0.5 gate). State probes: place 0.940, keepsake 0.859, actor 0.895, trust 0.682, mood 0.744, promise 0.624, move 0.908. Mean 0.807. Template nuisance 0.407. No dead dimensions, mean off-diagonal cosine 0.00045.
- **Stage 1 diagnostics (still collapsed pre-projector):** backbone before projector rank **0.0209**; 66.6% of its 512 dims have std < 0.05; mean per-dim std 0.0466. Post-projector rank 0.439. With batch statistics, post-projector rank is **0.698** (test) / **0.704** (val). Eval-vs-batch drift on val is still large: mean cosine **0.609**, min 0.242, relative L2 **0.864**, batch/eval rank ratio 1.75. Reducing the latent to 64 and using BN gives a much more usable latent, but does not fix the underlying backbone collapse or the projection's train/eval mismatch.
- **Stage 2 (pass):** all gates pass. Test R² vs no-change 0.749, cosine 0.834, five-way action matching **0.785** falling to **0.048** with action representations swapped, predicted rank retention 110%.
- **Stage 3 (one gate fails):** oracle joint **0.892** (place 0.965, keepsake 0.930, move 0.997) passes. Predicted-latent joint **0.547** passes the 0.50 absolute gate, but retains only **61.3%** of oracle (fails the 75% gate). Shuffled and zero latents both give joint 0.000. True-latent noise sweep: joint 0.860 at 0.5σ, 0.685 at 1σ, 0.283 at 2σ. Sampled outputs: 66% unique exact strings, 87% same-semantics consistency across four samples, 78% all four correct.
- **Overall:** `eval_summary.json` is `{"stage1": false, "stage2": true, "stage3": false, "all_pass": false}`.

The gains in this BatchNorm run are therefore from the smaller latent, the larger Stage 1 batch, the projector, and the refreshed split/training run: predicted readout rose from 0.338 to 0.547, oracle readout from 0.682 to 0.892, and action prediction from 0.627 to 0.785. The remaining failures are the still-collapsed pre-projector backbone and BatchNorm dependence, plus predictor error reducing readout from 0.892 to 0.547.

### LayerNorm-only projector: `d=64`, `B=256`, fresh seed 2028 (negative result)

After BatchNorm was identified as masking backbone collapse and drifting at eval, `BatchNorm1d` was removed from the projector. The replacement is `Linear → LayerNorm → GELU → Linear`, with the final Linear output unnormalized before SIGReg. Run: `runs/final_d64_b256_layernorm`, config `configs/final_d64_b256_layernorm.json`, data `data/synthetic_seed2028` (build and split seed 2028), 68.1M parameters.

**Tuning before test evaluation (training loss only):**

- `λ=0.25`, `lr=5e-4`, 24 epochs: stable but far under-converged. At epoch 16, `SIGReg=5.01`, prediction=0.56. Stopped before any test evaluation.
- `λ=0.5`, `lr=5e-4`, 24 epochs: stable, still under-converged. At epoch 11, `SIGReg=5.66`, prediction=0.67. Stopped before test.
- `λ=0.5`, `lr=1e-3`, 8% warmup, 32 epochs: plateaued at `SIGReg≈7.1`, prediction≈0.68 around epoch 10. Stopped before test.
- **Final tested setting:** `λ=0.8`, `lr=1e-3`, 8% warmup, 28 epochs. Final training loss: prediction=0.739, `SIGReg=4.315` (target ≈1.06). Warmup was raised and optimizer settings changed only after training-only checks; the seed-2028 test split was evaluated once after all stages.

| Metric | BatchNorm `d=64` (seed 2027) | LayerNorm-only `d=64` (seed 2028) |
|---|---:|---:|
| Projector train/eval drift, mean cosine | 0.609 | **1.0000** |
| Projector train/eval drift, mean relative L2 | 0.864 | **0.0000** |
| Backbone pre-projector rank fraction | 0.0209 | 0.0115 |
| Effective rank fraction after projector | 0.439 | **0.254** |
| Same-node view retrieval top-1 | 0.475 | **0.005** |
| Mean state probe | 0.807 | **0.306** |
| Template nuisance probe | 0.407 | 0.305 |
| Predictor R² vs mean | 0.677 | **0.010** |
| Predictor R² vs no-change | 0.749 | 0.823 (worse absolute error; predicts near mean) |
| Predictor cosine | 0.834 | 0.213 |
| Five-way action matching (chance 0.20) | 0.785 | **0.202** |
| Action-swap matching | 0.048 | 0.205 |
| Predictor residual std / coord | 0.504 | 0.463 |
| Decoder oracle joint | 0.892 | **0.000** |
| Decoder predicted joint | 0.547 | **0.000** |
| True-latent noise sweep (0.5σ / 1σ / 2σ) | 0.860 / 0.685 / 0.283 | 0.000 / 0.000 / 0.000 |
| Shuffled-latent / zero-latent joint | 0.000 / 0.000 | 0.000 / 0.000 |
| All gates | fail (Stage 1, Stage 3 retention) | **fail (Stages 1, 2, 3)** |

Per-attribute state probes collapsed to near chance: place 0.151, keepsake 0.077, actor 0.279, trust 0.447, mood 0.422, promise 0.516, move 0.249. Stage 2 did not learn transitions (matching at chance), and because the cached latents carried almost no usable state, the decoder oracle itself decoded to 0.000 joint accuracy. This is not a decoder failure: the encoder target was not informative.

**Conclusion of the LayerNorm attempt:** removing BatchNorm achieved exact zero train/eval drift, confirming the drift diagnosis, but this encoder/objective configuration could not simultaneously learn view invariance and satisfy SIGReg without BatchNorm's normalization. With stronger convex SIGReg weights, prediction and semantic alignment degraded; with weaker weights, SIGReg stayed far from its Gaussian target. Because Stage 1 and Stage 2 both failed, the conditional Stage 3b predicted-latent decoder fine-tune was **not run**. The BatchNorm `d=64` run remained the best result until the Option A/B pass below. Fixing the backbone collapse without reintroducing a drifting BatchNorm was the open problem.

### Option A: per-sample output LayerNorm + low λ (failed Stage 1 validation)

Projector became `Linear → LayerNorm → GELU → Linear → LayerNorm(64, elementwise_affine=False)`, with zero BatchNorm. Data/split seed 2029; config `configs/optionA_d64_outln.json`.

- `λ=0.10`, lr 5e-4, 24 epochs: stopped on validation loss while still under-regularized. At epoch 11 validation loss was 3.48 (`val_pred=0.065`, `val_sigreg=34.2`); training SIGReg was still 7.6. No test evaluation.
- `λ=0.25`, lr 5e-4, 24 epochs: best validation objective at epoch 21. Saved run `runs/optionA_layernorm_out_l025`. Validation gates:
  - rank fraction **0.401** (gate 0.50) — fail
  - same-node retrieval **0.055** (gate 0.50) — fail
  - mean state probe **0.403** (gate 0.60) — fail
  - template nuisance probe 0.379 — pass
  - projector drift exactly **1.0 / 0.0**
- Because Option A failed Stage 1 validation, Stage 2/3 were not run on this encoder and its test split was never evaluated.

### Option B: multi-positive InfoNCE on L2-normalized outputs (best run)

Switched Stage 1 to multi-positive InfoNCE (VL-JEPA style): 64 nodes × 4 views = 256 outputs, L2-normalized 64-D; for each anchor the other 3 views of its node are positives and all 252 views of other nodes are negatives. Temperature `τ=0.10`, lr 5e-4, 24 epochs, zero BatchNorm, output LayerNorm then L2 normalization. Data/split seed 2029, run `runs/optionB_infonce`, config `configs/optionB_d64_infonce.json`, 68.1M parameters. Best validation loss 0.1895 at epoch 21. Test was evaluated once after all stages.

**Stage 1 validation (used for go decision): all gates pass.**

| Validation metric | Value |
|---|---:|
| Effective rank fraction | **0.528** |
| Same-node view retrieval top-1 | **0.962** |
| Mean state probe | **0.606** |
| Template nuisance probe | 0.250 (prior 0.25) |
| Projector drift cosine / relative L2 | 1.0 / 0.0 |

**Stage 1 test (fresh split): rank fails narrowly; retrieval and probes pass.**

- Effective rank fraction **0.430** vs 0.970 Gaussian reference (gate 0.50) — **fail**.
- Same-node retrieval top-1 **0.983** vs 0.001 chance (gate 0.50) — pass.
- Mean state probe **0.659**: place 0.605, keepsake 0.655, actor 0.637, trust 0.723, mood 0.650, promise 0.747, move 0.599. Template probe 0.249.
- Backbone pre-projector rank **0.0155**, post-projector 0.430, projector drift exactly 1.0 / 0.0. Pre-projector collapse is still present; InfoNCE rescues the output geometry and view matching much better than SIGReg, but the test rank gate remains just below 0.50 (validation was above it).

**Stage 2 (SIGReg off): all gates pass.**

| Test metric | Value |
|---|---:|
| R² vs mean | 0.804 |
| R² vs no-change | 0.853 |
| Cosine to target | 0.905 |
| Five-way action matching | **0.992** |
| After action swap | **0.000** |
| Residual std / coordinate | 0.054 |
| Target / predicted rank fraction | 0.421 / 0.412 (98% retention) |

**Stage 3 (noisy-oracle decoder): all gates pass; Stage 3b not needed.**

| Control / metric | Joint | Place | Keepsake | Move |
|---|---:|---:|---:|---:|
| Oracle latent | **0.830** | 0.910 | 0.900 | 0.997 |
| Predicted latent | **0.672** | 0.873 | 0.817 | 0.963 |
| Shuffled latent | 0.002 | 0.272 | 0.152 | 0.007 |
| Zero latent | 0.000 | 0.158 | 0.100 | 0.200 |

- Predicted/oracle retention is **0.810**, above the 0.75 gate, so the conditional **Stage 3b predicted-latent decoder fine-tune was not run**.
- True-latent noise sweep: 0.788 at 0.5σ, 0.677 at 1σ, 0.282 at 2σ. Predicted readout (0.672) is essentially at the 1σ-noise level.
- Sampling from one latent: 65% unique exact outputs, 84% same-semantics consistency across four samples, 73% all four correct.

**Overall result:** Stage 2 passes, Stage 3 passes every gate including the 75% retention gate, and the decoder controls are clean. Stage 1 passes all validation gates and every test gate except effective rank (0.430 vs 0.50). `eval_summary.json` is `{"stage1": false, "stage2": true, "stage3": true, "all_pass": false}`. This is the strongest result so far: predicted readout rose from 0.547 (BatchNorm `d=64`) to **0.672**, action matching from 0.785 to **0.992**, and projection drift is exactly zero. The remaining failure is the Stage 1 test rank margin and the still-collapsed backbone before the projector.

## Unsupervised discrete-action smoke test (`unsupervised_vq.py`)

Goal: check whether hand-labeled moves can be replaced by codes learned from transition pairs, without touching the frozen Option B encoder or decoder.

**What is frozen and what is trained**

- Frozen: Option B encoder state latents (read from `runs/optionB_infonce/stage2_cache.pt`) and Option B Stage 3 decoder (`runs/optionB_infonce/decoder.pt`). No encoder or decoder parameter is updated.
- Trained: a tiny inverse dynamics model `Linear(128→256) → LayerNorm → GELU → Linear(256→256) → LayerNorm → GELU → Linear(256→64)`, a discrete codebook, and a fresh 4-layer forward predictor. At `d=64`: IDM 116,288 + predictor 202,048 + codebook 1,024 (`K=16`) = **319,360** trainable parameters.
- IDM maps `(z_t, z_{t+1})` to a unit-norm vector, quantizes by nearest codebook vector with a straight-through estimator, and adds commitment loss (`0.25`) plus codebook loss (`0.25`). The codebook is initialized from current IDM outputs, not labels, and unused codes are revived after 20 batches.
- Forward predictor sees only `(z_t, E[k])` and predicts `z_{t+1}`; smooth-L1 loss, Stage 2 SIGReg off, 80 epochs, batch 128, lr 1e-3, selected by validation smooth-L1 (best epoch 51).
- Ground-truth `move` labels and `action_text` are never read during training. `move` is read only in the post-hoc NMI/purity/contingency evaluation.

```bash
PYTHONPATH=src python -m tiny_jepa.unsupervised_vq \
  --data data/synthetic_seed2029 --base-run runs/optionB_infonce \
  --run runs/unsup_vq_idm_k16 --device cuda --codes 16
```

**Results on the seed-2029 test split**

| Metric | K=8 | K=16 |
|---|---:|---:|
| Active codes (test) | 8 / 8 | **16 / 16** |
| Code perplexity | 7.79 | **14.53** |
| Normalized code entropy | 0.987 | 0.965 |
| NMI with hidden moves | 0.420 | **0.562** |
| Code→move purity | 0.587 | **0.793** |
| Normal prediction smooth-L1 | 0.0030 | **0.0026** |
| Shuffled-`z_t` prediction smooth-L1 | 0.0129 | 0.0130 |
| Shuffled / normal error ratio | 4.31× | **5.08×** |
| Normal prediction cosine | 0.794 | **0.829** |
| Shuffled-`z_t` cosine | 0.104 | 0.122 |
| Frozen-decoder readout joint | 0.515 | **0.538** |
| Readout vs supervised Option B (0.672) | 76.7% | **80.1%** |
| All smoke gates | fail (NMI, purity) | **pass** |

K=16 codebook counts on the 600 test edges: `[32, 47, 55, 45, 50, 19, 29, 21, 22, 35, 32, 13, 65, 75, 30, 30]`. The contingency matrix shows several pure move clusters (e.g., code 1 all refuse, code 4 all reassure, code 10 all ask, code 15 all refuse), while other codes split or mix transitions. NMI 0.562 / purity 0.793 says the discovered codes carry substantial move information but are **not** a clean one-code-per-move partition; codes also encode transition context/other state factors.

The smoke-test gates used here (new, explicit, and deliberately modest for a synthetic sanity check): active codes ≥ 4, perplexity ≥ 3, NMI ≥ 0.50, purity ≥ 0.70, shuffled-`z_t` error ≥ 2× normal on both smooth-L1 and MSE, and readout joint ≥ 0.50.

**Interpretation and caveats**

- Replacing hand-labeled moves is viable for this smoke test: K=16 passes codebook health, blind move discovery, anti-leakage, and readout while the supervised Option B readout is 0.672 and the unsupervised-code readout is 0.538.
- Shuffling `z_t` while keeping the code raises prediction error **5.08×** (cosine 0.829→0.122). The code does not encode the next state well enough to bypass the context.
- **Action-selection caveat:** for the readout test, the code for each test edge is inferred by the IDM from the observed pair `(z_t, z_true_{t+1})`. The forward predictor and decoder then see only `(z_t, code)`. This validates a discrete action bottleneck/readout, not autonomous action selection; choosing a code without knowing the next state would need a separate policy or search.
- K=16 was tried after K=8 failed NMI/purity on the same seed-2029 test split, so K=16 is not a pristine one-shot test estimate; K=16 is within the requested K=8-or-16 range. A fresh seed would be needed for confirmation.
- The supervised labels were hidden from training, not from the evaluator; NMI/purity are the only places moves are used.

## Autonomous policy head and zero-peeking rollouts

Script: `src/tiny_jepa/autonomous_policy.py`; run: `runs/autonomous_policy/`. Frozen: Option B encoder and decoder, plus the K=16 VQ-IDM and forward predictor from `runs/unsup_vq_idm_k16/`. Trainable: only a 27,152-parameter policy `MLP(64→128→128→16)` predicting the IDM-inferred code from `z_t` (the encoder's history-state summary). 80 epochs, best validation CE 2.105 at epoch 14; test policy CE 2.376.

```bash
PYTHONPATH=src python -m tiny_jepa.autonomous_policy \
  --data data/synthetic_seed2029 --base-run runs/optionB_infonce \
  --vq-run runs/unsup_vq_idm_k16 --run runs/autonomous_policy --device cuda
```

**Policy health (test edges):** top-1 **0.173**, top-3 **0.472**, mean predictive entropy **2.090 nats** (uniform 16-code entropy is 2.773), mean max probability 0.259. Argmax uses all 16 codes (perplexity 12.10). During rollouts all 16 codes are sampled (pure-latent perplexity 13.49, re-encoded 14.17), so the policy is not mode-collapsed to 1–2 codes.

**One-step autonomous generation** (test start states; sampled code, no target access): speaker prefix 1.000, place 0.792, keepsake 0.733, valid template/move detected 1.000, all-four **valid 0.533**. All 16 codes sampled (perplexity 14.15).

**Four-turn rollout drift (test start states, sampled codes only):**

| Step | Pure-latent valid | Pure norms in→pred | Pure cosine(in,pred) | Pure cosine(next,start) | Re-encoded valid | Re-encoded round-trip cosine | Re-encoded cosine(next,start) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.608 | 1.000→0.956 | 0.374 | 0.374 | 0.433 | **0.833** | 0.371 |
| 2 | 0.392 | 0.956→0.949 | 0.409 | 0.459 | 0.542 | **0.747** | 0.550 |
| 3 | 0.250 | 0.949→0.957 | 0.458 | 0.285 | 0.392 | **0.670** | 0.446 |
| 4 | 0.192 | 0.957→0.954 | 0.485 | 0.364 | 0.308 | **0.529** | 0.416 |

- **Latent norm does not explode** in either mode: pure-latent norms stay 0.949–0.956; re-encoded norms are exactly 1.0 because the frozen Option B encoder applies output LayerNorm/L2. The drift is semantic, not a scale blow-up.
- **Semantic coherence decays.** Smooth grammar and speaker prefixes persist, but place/keepsake values drift within a rollout (for example harbor→library), and the re-encoded round-trip cosine falls 0.833→0.529 across steps. Pure-latent and re-encoded modes both degrade; re-encoding partially restores valid scene facts at steps 2–3 but does not prevent terminal drift.
- Gates: code health, policy entropy, and sampling diversity pass; one-step valid≥0.65 fails (0.533), pure-latent step-4 valid≥0.50 fails (0.192), re-encoded step-4 valid≥0.50 fails (0.308). `policy_eval.json` has `all_pass=false`.

**Interpretation.** The policy learns a genuinely broad distribution over codes and avoids collapse, and the one-step model can generate valid individual turns about half the time. But sampled codes are not yet context-compatible enough: switching to turn 2 and beyond progressively corrupts scene facts. A code-sampling policy with no lookahead cannot guarantee the exact place/keepsake/actor consistency that the supervised true-move baseline enjoyed (0.672 readout). This is the expected limitation of adding an autonomous action sampler on top of fuzzy 16-code action clusters, not a failure of the frozen predictor/decoder plumbing.

**Five pure-latent autonomous transcripts** (seed 2029, codes sampled only from the policy):

```text
[1] start node=7920 place=harbor keepsake=locket pair=[june,rowan]
    k=02 valid=True  | rowan: i will reveal the truth, june: the locket is why i came to the harbor.
    k=13 valid=False | june: i must ask you, rowan, about the locket here at the library.
    k=02 valid=False | rowan: i confess, june: i came to the library because of the locket.
    k=08 valid=False | june: i confess, rowan: i came to the library because of the locket.

[2] start node=7926 place=rooftop keepsake=key pair=[mira,june]
    k=13 valid=False | june: i must ask you, mira, about the key here at the library.
    k=03 valid=False | mira: i must ask you, theo, about the notebook here at the rooftop.
    k=13 valid=False | june: i must ask you, rowan, about the notebook here at the library.
    k=09 valid=True  | mira: i will reveal the truth, theo: the key is why i came to the rooftop.

[3] start node=7932 place=garden keepsake=photograph pair=[mira,june]
    k=14 valid=True  | june: no, mira: i refuse to leave the garden, and the photograph stays with me.
    k=04 valid=True  | mira: i give you my word, june: the photograph is safe here at the garden.
    k=07 valid=False | june: what a precious notebook, mira; does it shiver every time we pass the garden?
    k=10 valid=False | mira: let me ask, june: is the letter still here at the garden?

[4] start node=7938 place=garden keepsake=photograph pair=[theo,rowan]
    k=06 valid=False | rowan: i confess, theo: i came to the garden because of the notebook.
    k=13 valid=False | theo: i reassure you, sera: the photograph belongs here at the harbor with me.
    k=13 valid=True  | rowan: i give you my word, theo: the photograph is safe here at the garden.
    k=06 valid=False | theo: i confess, rowan: i came to the garden because of the locket.

[5] start node=7944 place=kitchen keepsake=key pair=[mira,theo]
    k=04 valid=True  | theo: i give you my word, sera: the key is safe here at the kitchen.
    k=08 valid=True  | mira: what a precious key, theo; does it shiver every time we pass the kitchen?
    k=03 valid=True  | theo: i reassure you, sera: the key belongs here at the kitchen with me.
    k=12 valid=False | mira: what a precious key, theo; does it shiver every time we pass the library?
```

The full generation previews for both modes are in `runs/autonomous_policy/policy_eval.json`.

## What this cannot establish

- That the same method works on natural open-ended roleplay. The synthetic world is closed, deterministic given the move, and has exact state cards. Natural dialogue has branching replies that can make deterministic latent prediction average incompatible futures.
- That SIGReg guarantees useful conditional predictions. It constrains only the marginal embedding distribution.
- That latent Euclidean distance ranks progress toward a goal. The LR-JEPA ambiguity result warns against this.
- That deeper latent search helps. LR-JEPA's search gains were on deterministic rule graphs; deeper search hurt on compositional tasks. Roleplay is compositional, so search is out of scope until one-step prediction and readout are independently validated.

## Source notes

Design choices follow the sources discussed before implementation:

- LeJEPA (`arXiv:2511.08544`): view-mean invariance + SIGReg, no EMA/stop-grad, gradient clipping.
- LLM-JEPA (`arXiv:2509.14252`): paired semantic views, but keeps token loss; not used as the architecture here.
- VL-JEPA (`arXiv:2512.10942`): predictor/target-encoder/decoder decoupling pattern; its Y-decoder recipe is underspecified, so this repo trains and tests its own readout.
- Good-View Text JEPA (`arXiv:2610.39302`): independent views of the same state, trimming/masking as augmentation, nuisance controls, and decoder noise matched to latent error.
- LR-JEPA notes supplied after the initial plan: `z_a = E(a|h)`, smooth-L1 + SIGReg (`lambda=1`, 256 projections) over executed and counterfactual actions, predictive ambiguity warning, and one-step-only sanity test. The full LR-JEPA paper text was not independently readable from OpenReview in this environment.

## Real-text run: NPCv2 + LimaRP (first pass)

Date: 2026-12-20. Run: `runs/real_d128/`; code: `real_data.py`, `real_prepare.py`, `real_model.py`, `real_train.py`, `real_eval.py`. Full logs/report: `runs/real_d128/real_eval.log`, `runs/real_d128/real_eval.json`. Preparation details and dataset statistics: `docs/real_data_inspection.md`.

### Data and views

- NPCv2 train/val: **22,500 / 2,500** assistant-only target turns (5–100 words, assistant/model following user), split 90/10 by conversation, selected with seed 2029. System prompts are kept as encoder context (max 240 BPE tokens; only 1,508/22,500 train and 206/2,500 val targets had a system prompt among the sampled conversations). Histories keep the last 8 turns.
- LimaRP OOD: **2,983** assistant (`<FIRST>`) turns under the same parser/filter; system context synthesized from names + persona + scenario (capped at 240 tokens). Dataset is strictly held out.
- Tokenizer: 16,384-token byte-level BPE trained only on an NPCv2 sample (5,000 conversations, 66.8M chars).
- Views: EN→DE→EN and EN→FR→EN MarianMT round-trips cached for 27,493 unique target strings; actual throughput in the full pass was ~48–56 turns/s per direction. Empty French round-trips (3 train, 1 val, 1 OOD) fall back to the original in code. 
- Model budget: encoder 34.1M + decoder 50.8M + VQ-IDM/codebook 0.17M + history predictor 3.22M + policy 0.42M = **~88.7M parameters** at `d_state=128`, BPE vocab 16,384.

### Training done

1. **Stage 1 InfoNCE** (`d_state=128`, 3 views, B=96×3=288, zero BatchNorm, output LayerNorm(affine=False) + L2 normalization): 8 epochs, batch length-bucketed to avoid padding spikes; train InfoNCE 0.550→0.053, val InfoNCE 1.231→**0.256**. Best epoch 8. Encoder 34.1M. Training ~2 min/epoch on the 3080.
2. **Latent cache:** 116,794 unique encoder inputs encoded once with the frozen encoder. Per-turn latents are `[BOS] <|system|> system <|turn|> turn [STATE]`; context history is the last 8 original turns with learned role embeddings. Target latent is the mean of the 3 view embeddings.
3. **Stage 2 VQ-IDM + causal history predictor** (K=32 codes, 4-layer d256 causal Transformer over 8 left-padded history latents + code, SIGReg off, 40 epochs, codebook initialized from IDM outputs and dead-revival patience 20): train loss 0.0074→0.0020, best validation at epoch 21; codebook 32/32 active, perplexity 30.5 on val; residual std 0.0724. IDM 165k + codebook 4k + predictor 3.22M params.
4. **Policy** (causal Transformer, 2 layers d128, 416.8k params): 60 epochs, **severe overfitting** (train CE 0.011 at epoch 60 vs best val CE 3.073 at epoch 5; uniform CE over 32 codes is ln 32 = 3.466). No label supervision was used; targets are frozen IDM codes from train pairs.
5. **Stage 3 decoder** (same 10-layer d512 cross-attention architecture, state_dim 128, style embedding for the single assistant role, noise std 0.0724 calibrated from val residual, 6 epochs, batch 32): train CE 5.64→3.13, val NLL 4.97→**4.272** (ppl 71.6), flattening at epoch 6; best checkpoint epoch 6. 50.8M params.

### Real-text gates

Stage 1 is evaluated on the frozen validation/OOD caches; Stage 2 uses codes inferred by the frozen VQ-IDM from true `(z_prev, z_next)`; Stage 3 uses the frozen decoder. NLL is teacher-forced token cross-entropy over the target original turns; semantic cosine compares Stage 1 embeddings of greedily decoded text against the target original turn (decoded subset: 300 val + 300 OOD; NLL over all targets). Gates are listed in `real_eval.json`.

| Gate / metric | NPCv2 val (2,500) | LimaRP OOD (2,983) |
|---|---:|---:|
| Stage 1 same-target cross-view retrieval top-1 | **0.934** (chance 0.00027) | **0.940** (chance 0.00022) |
| Stage 1 effective rank fraction (d=128) | 0.459 (fail ≥0.50) | 0.207 (fail) |
| Stage 1 projector train/eval drift | 1.0 / 0.0 | 1.0 / 0.0 |
| Stage 2 R² vs no-change | **0.608** | **0.392** |
| Stage 2 prediction cosine | 0.522 | 0.492 |
| Stage 2 MSE normal → shuffled history | 0.00524 → 0.00742 (1.42×) | 0.00561 → 0.00701 (1.25×) |
| Stage 2 active codes / perplexity | **32/32 / 30.5** | 25/32 / 5.72 (fail ppl≥16) |
| Policy test top-1 / top-3 | 0.146 / 0.317 | 0.351 / 0.656 |
| Stage 3 NLL: oracle / predicted / shuffled / zero | 4.272 / 4.409 / 4.741 / 4.580 | 5.382 / 5.448 / 5.503 / 5.480 |
| Stage 3 perplexity: oracle / predicted / shuffled / zero | 71.6 / 82.2 / 114.6 / 97.6 | 217.4 / 232.3 / 245.4 / 239.7 |
| Stage 3 semantic cosine: oracle / predicted / shuffled / zero | 0.594 / 0.375 / 0.022 / -0.015 | 0.510 / 0.363 / 0.205 / 0.178 |
| Gates passed | **8 / 10** | **7 / 10** |

The relative Stage 3 controls behave correctly on both splits: oracle NLL < predicted NLL < shuffled/zero, and predicted semantic cosine exceeds both controls (on val, shuffled/zero semantic cosine are near zero; on OOD they are much lower than predicted). Stage 2 beats no-change and has a healthy codebook in-domain. However, the real-text run **fails overall**:
- Stage 1 effective rank fraction is below 0.50 on val and much lower OOD (0.207), so the latent cloud is dimensionally collapsed even though cross-view retrieval is excellent.
- Stage 2's shuffled-history error spike is only 1.42× val / 1.25× OOD (gate 2×), so history dependence is weaker than wanted; OOD codebook perplexity is only 5.72 because of domain shift.
- **Qualitative English is not usable.** With 6 epochs of decoder training and NLL ~4.3, greedy decoding degenerates into repeated phrases ("You are my best friend..." repeated hundreds of times; similar loops in rollouts). The absolute perplexities (72–232) and repetition show the 50M decoder is far from fluent real roleplay; relative control ordering alone is not sufficient. The model and code path work, but the real-text quality bar is not met.
- The policy also overfits quickly (best val CE at epoch 5) and is not useful for long autonomous rollouts. Real rollouts in `real_eval.json` feed held-out user turns as external inputs (assistant-only setup); they are preserved as a diagnostic, not as a successful demo.
- Qualitative examples are the first five clean-screen val examples; rollouts are three val episodes chosen deterministically, with only generated assistant turns sampled, and are kept in full in `real_eval.json`.

### Immediate next steps suggested by these results

1. Fix Stage 1 rank/OOD shift: larger batch or rank-aware/InfoNCE regularization, more epochs, and/or evaluation of a smaller d=64 if 128-d isn't filling; keep the strong cross-view retrieval.
2. Make Stage 2 anti-leakage meaningful: stronger history dependence, e.g. train with code-dropout/context-shuffling or a larger context window; inspect why the 32 codes are mostly target-action-specific and OOD-collapsing.
3. Stage 3 needs a much stronger decoder/data budget or a different bottleneck if exact wording matters: current one-vector readout is too weak for free-form English; consider reduced target length/subset, more parameter/epoch budget, regularization/dropout, and early stopping. Do not present relative NLL ordering as linguistic quality.

## Pretrained ears + pretrained mouth run (same 27,493 targets/views)

Run: `runs/real_pt_d128/`; code: `real_ear.py`, `real_mouth.py`, `real_pretrained_eval.py`. The cached NPCv2/LimaRP targets and Marian views were reused; no translation was rerun.

### Architecture / training

- **Ears:** frozen `sentence-transformers/all-MiniLM-L6-v2` (22.7M) + trainable zero-BatchNorm InfoNCE head (`384→384→128`, LayerNorm(affine=False), L2 norm; 197,888 params). 20 epochs on precomputed MiniLM features; best val InfoNCE **0.527** at epoch 15. Exact zero train/eval drift. Histories/targets use mean-pooled MiniLM features of `(system, turn)` pairs, truncated to 256 WordPiece tokens.
- **Brain:** retrained from scratch on the new 128-d latents. VQ-IDM K=32 + 3.22M 4-layer causal history predictor (8 turns), best val at epoch 18; 32/32 active codes, val perplexity 30.57, residual std **0.0713**. Policy (416.8k) again overfit quickly: best val CE 3.183 at epoch 3, then train CE →0.009 while val CE →9.65.
- **Mouth:** `HuggingFaceTB/SmolLM2-135M` (134.5M) + prefix MLP (2.43M) mapping `z` to 8 soft prefix embeddings, then target tokens only; **no dialogue history is ever visible to the mouth**. Full fine-tune of SmolLM2 + projector for 1 epoch on 22.5k target turns with bf16 autocast, gradient checkpointing, micro-batch 8 × accum 2, target max 160 SmolLM tokens, calibrated z noise 0.0713. Train CE 3.04; **val NLL 2.968 / perplexity 19.46** (previous from-scratch decoder: 4.272 / 71.6). No history tokens are passed.
- **Total parameters:** ~**163.7M** (MiniLM 22.7 + InfoNCE head 0.20 + VQ-IDM/predictor ~3.39 + policy 0.42 + SmolLM2 134.5 + prefix MLP 2.43), under 200M.

### Gates (same 12 checks, now including explicit “sharp control” checks)

| Metric | NPCv2 val | LimaRP OOD |
|---|---:|---:|
| Stage 1 cross-view retrieval top-1 | **0.973** | **0.980** |
| Stage 1 effective rank fraction | **0.570** pass | 0.355 fail |
| Stage 1 drift | 1.0 / 0.0 | 1.0 / 0.0 |
| Stage 2 R² vs no-change | **0.505** | **0.151** |
| Stage 2 prediction cosine | 0.523 | 0.784 |
| Stage 2 normal → shuffled-history MSE | 0.00508 → 0.00858 (**1.69×**, fail 2×) | 0.00290 → 0.00821 (**2.83×**, pass) |
| Stage 2 active codes / perplexity | **32/32 / 30.57** | 27/32 / **10.48** (fail ppl≥16) |
| Policy top-1 / top-3 | 0.118 / 0.266 | 0.216 / 0.499 |
| NLL oracle / predicted / shuffled / zero | **2.968 / 3.022 / 3.129 / 3.098** | **3.507 / 3.531 / 3.556 / 3.541** |
| Perplexity oracle / predicted / shuffled / zero | 19.5 / 20.5 / 22.8 / 22.1 | 33.3 / 34.2 / 35.0 / 34.5 |
| Semantic cosine oracle / predicted / shuffled / zero | 0.187 / **0.114** / 0.067 / 0.056 | 0.635 / **0.615** / 0.588 / **0.651** |
| Gates passed | **9 / 12** | **7 / 12** |

### What improved and what failed

**Improved:**
- English is now fluent and grammatical; the repetition collapse of the from-scratch decoder is gone. NLL dropped by ~1.3 nats in-domain and ~1.85 nats OOD.
- In-domain Stage 1 rank now passes (0.570 vs 0.459 before) and OOD retrieval is near-perfect (0.980).
- OOD Stage 2 history dependence now passes the 2× shuffled-error gate (2.83×; normal MSE 0.0029 → shuffled 0.0082), and OOD R² vs no-change is positive (0.151), although OOD codebook perplexity is still low (10.48).
- Basic Stage 3 ordering holds on val: oracle NLL < predicted < shuffled/zero, and predicted semantic cosine > shuffled/zero.

**Still failing / crucial warning confirmed:**
- Stage 1 OOD rank still fails (0.355).
- Val shuffled-history error is only 1.69× (<2×); OOD codebook perplexity 10.48 (<16).
- **SmolLM2 coasts on its prior.** The predicted-vs-shuffled/zero NLL gaps are only ~0.08–0.11 nats val and **0.009–0.024 nats OOD**, far below the 0.5-nat “sharp degradation” check. Semantic gaps are also below 0.1 in-domain; **on OOD the zero latent gets higher semantic cosine (0.651) than predicted (0.615) and oracle (0.635)**, so fluent English is mostly coming from the pretrained mouth rather than faithful latent conditioning. Both strict control gates fail in-domain and OOD.
- Qualitative samples are fluent but frequently drift to unrelated characters/scenes and sometimes explicit content; rollouts are readable English but not faithful to the held-out conversation. They do not demonstrate latent-conditioned roleplay.

The pretrained-ear/mouth stack solves the fluency problem and improves real-text NLL substantially, but it does **not** yet prove the JEPA latent is the controlling signal for generation. The next step should be to strengthen the prefix/control pressure (e.g. prefix dropout, stronger control contrast, larger latent/prefix capacity, and evaluate control gaps before trusting fluent samples).

## Phase 3a: frozen SmolLM2 with 16-token prefix (and stopping before Phase 3b)

Run: `runs/real_pt_p3a/` (hard-linked to frozen Stage 1/Stage 2 artifacts in `runs/real_pt_d128/`; no ear/brain retraining or translation). Code changes: `real_mouth.py` (`--freeze-lm`, `--resume-from`, frozen optimizer path); checkpoint check: `real_p3_check.py`; centered semantic metric: `real_pretrained_eval.py`.

**Training.** SmolLM2-135M completely frozen. Prefix projector enlarged `128 → 512 → 16 × 576` = **4,793,856** trainable parameters; n_prefix=16. Six epochs, Oracle latents, **zero Gaussian noise**, micro-batch 16 with gradient checkpointing. Train CE 3.037→2.608, validation NLL 3.021→**2.971** (ppl 19.5), best epoch 6; ~5.5 min/epoch. Total stack now **~166.0M parameters** (still <200M).

**Checkpoint check (`p3a_check.json`, required before Phase3b):**

| NPCv2 val NLL | Phase 3a |
|---|---:|
| Oracle | **2.971** |
| Predicted | 3.124 |
| Shuffled latent | 3.431 |
| Zero latent | 3.360 |
| Zero − Oracle gap | **0.388 nats** |
| Shuffled − Oracle gap | 0.460 nats |
| Predicted − Oracle gap | 0.153 nats |

The required Oracle-vs-Zero gap target was ≥0.4–0.5 nats; it reached only **0.388** (though shuffled−Oracle reached 0.460), and the Oracle examples recovered prompt topics only partially (`bully`/`bullying` and `glasses` appear in some Oracle outputs; `nerd` topic is not consistently recovered; predicted outputs remain largely unrelated). Per the stated stopping rule, **Phase 3b was not run**. The logs are `p3a_check.log` and `p3a_train.log`.

### Final evaluation with split-mean-centered semantic cosine

Decoded and target Stage 1 embeddings are now mean-centered using the split target mean, then L2-normalized before cosine. This removes the narrow-cone inflation seen in the previous run.

| Metric | NPCv2 val | LimaRP OOD |
|---|---:|---:|
| Stage 1 rank fraction / retrieval | 0.570 / 0.973 | 0.355 / 0.980 |
| Stage 2 R² vs no-change / shuffled-history ratio | 0.505 / 1.69× | 0.151 / 2.83× |
| Stage 2 active codes / perplexity | 32 / 30.57 | 27 / 10.48 |
| NLL oracle / predicted / shuffled / zero | **2.971 / 3.124 / 3.431 / 3.360** | **3.614 / 3.718 / 3.715 / 3.744** |
| Perplexity oracle / predicted / shuffled / zero | 19.5 / 22.7 / 30.9 / 28.8 | 37.1 / 41.2 / 41.1 / 42.3 |
| Centered semantic oracle / predicted / shuffled / zero | **0.276 / 0.153 / 0.047 / 0.041** | **0.570 / 0.539 / 0.488 / 0.454** |
| Gates passed | **10 / 12** | **7 / 12** |

What changed relative to the prior pretrained-mouth run: in-domain predicted-vs-control semantic cosine now shows a clear gap (+0.106/+0.112 over shuffled/zero, passing the 0.1 drop check), and in-domain predicted NLL is worse than oracle by 0.153 but better than shuffled/zero by 0.235–0.307. However:
- The Oracle−Zero NLL gap (0.388) is just below the 0.4 target, and predicted−Oracle is only 0.153.
- The NLL control gap predicted-vs-zero is 0.235 (<0.5 gate); the NLL **oracle-shuffled** gap passes but is not the checkpoint target.
- OOD predicted NLL (3.718) is marginally worse than shuffled (3.715) and only 0.026 better than zero; centered semantic gap predicted−shuffled is 0.051 (<0.1).
- Stage 2 still fails in-domain shuffled history (1.69×) and OOD codebook perplexity (10.48), and Stage 1 OOD rank remains 0.355.

**Qualitative.** SmolLM2 is fluent, but output is still only loosely related to context. Sample Oracle outputs mention `bully`/`bullying` and `glasses` in some examples, but `predicted` outputs often drift to unrelated characters or stories; the three sampled rollouts are coherent English but not faithful to the held-out conversation. Full 5 examples and 3 rollouts are in `runs/real_pt_p3a/real_pretrained_eval.json`.

**Decision.** Frozen-SmolLM2 + 16-token prefix alignment did not open a large enough Oracle-vs-Zero gap to justify Phase 3b under the given rule (0.388 vs ≥0.4–0.5; unreliable topic recovery). Consistent with the stopping instruction, the next limitation to investigate is the **128-D InfoNCE bottleneck / prefix capacity / data scale**, not further unfreezing SmolLM2.

## LCM-style sentence beats + reconstructive autoencoder (`exp/lcm-sentence-ae`)

Branch: `exp/lcm-sentence-ae` from `main` (`4dd54fb`, tag `baseline-real-pt-d128`). New code: `src/tiny_jepa/lcm_data.py`, `lcm_ae.py`, `lcm_train_ae.py`, `lcm_eval_ae.py`, `lcm_metrics.py`, `lcm_prepare_latents.py`, `lcm_eval.py`, `tests/test_lcm_sentence.py`; config `configs/lcm_sentence_ae.json`; committed summaries under `reports/lcm_sentence_ae_*`.

### SONAR check and fallback

`sonar-space==0.5.0` requires `fairseq2>=0.5.2`. There is no `fairseq2` wheel for this environment (`torch 2.16.0+cu132`), and a dry-run resolution would downgrade the existing stack (`torch 2.16→2.9.1`, `transformers 5.27→4.57.6`, etc.). Per the fallback instruction we built a compact reconstructive sentence autoencoder instead.

### Data: single-sentence beats

- Split turns into sentence beats of **5–25 words**; preserved `conversation_id`, `turn_index`, `beat_index`, `role`, and sequential 8-beat histories.
- NPCv2 conversation split 90/10 (seed 2029): 690 train conversations / 291 val conversations, 80k train sentences, 30k train target beats (assistant beats with ≥1 preceding beat), 2,500 val target beats; 3,000 LimaRP OOD target beats over 301 conversations. LimaRP `<FIRST>`/`<SECOND>` placeholders are mapped to the conversation's actual character names before splitting.

### Stage 1: reconstructive sentence autoencoder (No InfoNCE)

- **Architecture:** T5-small encoder (lightly tuned) → 4 learned cross-attention slot queries → **4×128 latent bottleneck** (512-d) → linear memory projection → T5-small decoder. 60.77M params. Objective: strict token reconstruction cross-entropy on single sentences.
- **Training:** 4 epochs (lr 5e-4, encoder lr 5e-5) → 4 continuation epochs (3e-4 / 3e-5) → 2 final epochs (2e-4 / 2e-5), batch 64, max 48 T5 tokens; best val CE 0.3678.

**Hard Gate 1 (Oracle reconstruction, beam=4, max 40 tokens): PASS.**

| Gate 1 metric | NPCv2 val (n=2500) | LimaRP OOD (n=3000) |
|---|---:|---:|
| Corpus BLEU / BLEU-4 | **0.7176 / 0.6000** | **0.6323 / 0.4926** |
| ROUGE-L F1 | **0.9029** | **0.8666** |
| MiniLM semantic cosine | **0.9410** | **0.9283** |
| Exact match | 0.4888 | 0.3107 |
| Content-word recall | 0.9064 | 0.8858 |
| Proper-noun recall | 0.5866 | 0.5824 |
| Keyword probes (nerd / glasses / bully) | **1.00 / 0.885 / 1.00** | **1.00 / 0.941 / 0.00** (1 OOD probe missed) |

Ten representative held-out `(Original → Oracle Reconstruction)` pairs (all 10 stored in `reports/lcm_sentence_ae_gate1_eval.json`; full log `runs/lcm_sentence_ae/gate1_eval.log`):

```text
[val] I grab your shirt again.* Listen, nerd!
   -> I grab your shirt again.* Listen, nerd!
[val] Tanya Blake, one of the most popular girls in school, and number #1 bully.
   -> Tanya Tanya, one of the most popular girls in school, and number #1 bully.
[val] Laurien: *Her eyes narrow dangerously at his words, lips curling into a sneer.* An understanding?
   -> Laurie: *Her eyes narrow narrow dangerously at his words, lips curling into a sneer.* An understanding?
[val] *A harsh, mirthless laugh escapes her.* You truly are more foolish than I gave you credit for, human.
   -> *A harsh, mirthless escape escapes her.* You truly are more than foolish you are more than worthy of credit, I gave for you.
[val] (She is a beautiful 21 year old girl with shoulder length black hair, purple eyes and very beautiful hourglass figure.
   -> (She is a beautiful 21 year old girl with full shoulder length hair, black hair, purple eyes and very beautiful picture gallery.*
[ood] She raised her hands up then and wrapped both around the piece of glass he held.
   -> She raised her hands up and then wrapped them back and then wrapped around the piece of glass he held.
[ood] She tossed her towel over her shoulder and walked up to the shower, looking up for a face first and seeing Zena.
   -> She tossed her towel over her shoulder and walked up to the shower, looking up for a face, looking up for a face and seeing Zena.
[ood] Violet grew up in an all girls house.
   -> Violet grew up in an all girls house.
[ood] Because they were all women, they were all extremely comfortable with themselves and their nudity.
   -> Because they were all women, they were all very comfortable with themselves and their nudity.
[ood] That particular day was wild.
   -> That particular day was wild.
```

The canonical nouns (`nerd`, `glasses`, `bully`) and character names (`Tanya`, `Zena`, `Violet`) are retained in representative probes; some sentences still show repetition/paraphrase drift, so Stage 2 is best interpreted as sentence-level, not exact-copy, prediction.

### Stage 2: from-scratch VQ-IDM + causal latent predictor + policy

Stage 1 autoencoder is frozen. AE latents are standardized with train-target mean/std for Stage 2 (`state_dim=512`, history=8 sentence beats); inverse transform is applied before decoding. Trained from scratch with the existing `real_train.py` Stage 2/policy code on 30k train target beats with 8-beat histories:

- **K=32 VQ-IDM + causal predictor** (predictor 3,416,576 params, IDM 460,800): 40 epochs, best val L1 **0.3793** (epoch 11); val R² vs no-change **0.532**, cosine **0.329**, 32/32 codes active, code ppl 30.10; OOD R² **0.509**, cosine **0.317**, 32/32 active, code ppl 23.65. Shuffled-history MSE ratio is 1.06× val / 1.02× OOD because the IDM code carries most of the transition signal in this short-beat setup.
- **Policy** (465,952 params): 60 epochs, best val CE **3.3096** (epoch 3), top-1 0.094 / top-3 0.226 val (0.107 / 0.266 OOD); it overfits after early epochs but is only used to pick `k` in autonomous rollouts.

### End-to-end decoding (frozen Stage 1 decoder, greedy, max 40 tokens)

All modes share identical raw sentence-beat histories. Predicted uses the frozen predictor conditioned on the IDM-inferred code from the true target latent; shuffled permutes target latents across examples; zero is the raw zero Stage 1 latent.

| Metric | NPCv2 val | LimaRP OOD |
|---|---:|---:|
| **Oracle** BLEU / ROUGE-L / semantic cosine | 0.686 / 0.889 / **0.933** | 0.587 / 0.846 / **0.919** |
| **Predicted** BLEU / ROUGE-L / semantic cosine | **0.0034 / 0.117 / 0.253** | **0.0031 / 0.119 / 0.264** |
| **Shuffled** BLEU / ROUGE-L / semantic cosine | 0.000 / 0.053 / 0.125 | 0.0020 / 0.068 / 0.185 |
| **Zero** BLEU / ROUGE-L / semantic cosine | 0.000 / 0.084 / 0.171 | 0.000 / 0.075 / 0.141 |
| Predicted beats Shuffled + Zero on BLEU/ROUGE-L/semantic | **yes** | **yes** (primary BLEU; BLEU-4 is ≤0.0002 noise) |

Non-oracle BLEU is near zero (single-sentence latent prediction is hard), while ROUGE-L and semantic cosine show consistent predicted > shuffled/zero ordering on both val and OOD. Full 5 side-by-side examples and 3 autonomous 4-beat rollouts (policy-sampled `k`, T5 beam=4) are in `reports/lcm_sentence_ae_eval.json`. Example (val idx 1366): target `I grab your shirt again.* Listen, nerd!` → Oracle exact; Predicted `*I look at you I grin.* ...`; Zero is the same generic `*I stand up to the rage, barely helping me out.* Is this way of laughter?` for all contexts. Rollout codes: conv 20638 `[27,18,5,19]`, conv 9913 `[30,24,12,7]`, conv 18714 `[17,29,12,11]`.

## Conditional Flow Matching Stage 2 over frozen LCM sentence latents (`exp/lcm-flow-matching`)

Branch: `exp/lcm-flow-matching` from `exp/lcm-sentence-ae` (`945b017`). **Stage 1 is frozen** (60.77M T5-small 4×128 reconstructing sentence autoencoder, `runs/lcm_sentence_ae/ae_best.pt`; no retraining), and cached **standardized 8-beat sentence latents** (`data/lcm_sentence/latents`) are reused. The old LCM Stage 2 L1-regression + K=32 VQ-IDM + policy pipeline is removed from this branch's pipeline; its stale `reports/lcm_sentence_ae_{stage2,policy}_metrics.json` files were deleted. New code: `src/tiny_jepa/lcm_flow.py`, `lcm_train_flow.py`, `lcm_eval_flow.py`, `tests/test_lcm_flow.py`; config `configs/lcm_flow_matching.json`; summaries `reports/lcm_flow_matching_*`.

### CFM predictor (5,235,968 params)

- **Context encoder:** 4-layer causal Transformer over the 8-beat latent history (512-d beat projection, beat position embeddings, user/assistant role embeddings, left-padding mask); 3,293,440 params.
- **Velocity network:** 2 cross-attention blocks over context, `z_tau` projection + sinusoidal `tau` embedding MLP, learned null context token; 1,942,528 params; outputs 512-d velocity.
- **Flow matching:** `z_tau=(1-τ)eps+τ z_{t+1}`, `τ~U(0,1)`, `eps~N(0,I)`, target `u=z_{t+1}-eps`, MSE loss. **CFG dropout 10%** replaces context with the learned null token during training.
- **Training:** 30k train beats, 80 epochs, batch 512, lr 3e-4, cosine schedule, seed 2040. Val flow MSE improved **2.0358 → 1.4968** (best epoch 74).
- **Sampling:** **16-step Heun ODE** from τ=0→1, standardized latents inverse-transformed and decoded by the frozen T5-small decoder (greedy, max 40 tokens). Evaluated CFG scales 1.0 and 1.5 (2.0 supported).

### Evaluation: NPCv2 val (n=2500) and LimaRP OOD (n=3000)

| Mode | Val BLEU-1 | Val BLEU-4 | Val ROUGE-L | Val semantic | Val SmolLM PPL | OOD BLEU-1 | OOD BLEU-4 | OOD ROUGE-L | OOD semantic | OOD SmolLM PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oracle | 0.8444 | 0.5628 | 0.8887 | 0.9329 | 74.1 | 0.7983 | 0.4402 | 0.8459 | 0.9185 | 86.1 |
| CFM cfg=1.0 | 0.0738 | 0.0000 | 0.0732 | 0.1697 | 323.0 | 0.0824 | 0.0000 | 0.0746 | 0.1645 | 314.5 |
| **CFM cfg=1.5** | **0.0761** | 0.0000 | **0.0750** | **0.1803** | 310.0 | **0.0869** | 0.0000 | **0.0792** | **0.1818** | 296.7 |
| Shuffled-history cfg=1.0 | 0.0663 | 0.0000 | 0.0663 | 0.1405 | 305.2 | 0.0768 | 0.0000 | 0.0695 | 0.1518 | 290.8 |
| Shuffled-history cfg=1.5 | 0.0644 | 0.0000 | 0.0642 | 0.1380 | 298.6 | 0.0816 | 0.0000 | 0.0735 | 0.1648 | 289.9 |
| Unconditional / zero-context | 0.0689 | 0.0000 | 0.0674 | 0.1431 | 301.6 | 0.0701 | 0.0000 | 0.0630 | 0.1251 | 283.6 |

- **CFM cfg=1.5 beats both controls** (shuffled-history at cfg 1.0 and 1.5, and unconditional/zero-context) on **BLEU-1, ROUGE-L, and semantic cosine on both val and OOD**. CFM cfg=1.0 also beats all controls on BLEU-1/ROUGE-L/semantic except OOD semantic vs shuffled cfg=1.5 (−0.0003).
- **BLEU note:** BLEU-4 is exactly 0 for every sampled CFM mode (no 4-gram matches with targets), and the floor-smoothed corpus BLEU in the JSON is near-zero noise (OOD cfg=1.5 is not above controls there). BLEU-1 has clear, consistent control ordering and is the informative BLEU measure; all metrics are in `reports/lcm_flow_matching_eval.json`.
- **On-manifold sharpness / fluency:** CFM cfg=1.5 standardized latent norm mean/std = 24.6/2.1 val and 24.49/1.89 OOD vs real **22.32/3.01** and **21.85/2.51** (mean norm 1.10–1.12× real; norm std 0.70–0.75× real; per-dim std 1.10–1.13× real; 84–86% of samples within ±20% of real mean norm; cosine to target 0.046 vs shuffled 0.004/0.034 and unconditional ≈0). **No collapse to zero/mean**, but sampled latents sit slightly outward with narrower radial spread. Frozen SmolLM2-135M perplexity on a 200-example subset is 296.7–323.0 for CFM vs **74.1/86.1 Oracle** and 283.6–305.2 for controls: semantically above controls, but still substantially less fluent/grammatical than Oracle; rollouts are readable but error-prone.
- **Solver:** Heun 16 steps; `--solver euler`/`--steps` supported.

### Qualitative outputs

The same 5 val examples as the prior branch (indices `556, 1139, 1306, 1366, 1477`) were printed side-by-side as **History → Target → Oracle → CFM Predicted (cfg=1.5)** and saved in `reports/lcm_flow_matching_eval.json` (`examples_val`). Example: val idx 556 target `Tanya Blake, one of the most popular girls in school, and number #1 bully.` → Oracle `Tanya Tanya, one of the most popular girls in school, and number #1 bully.`; CFM predicted `"You could't be heard loudly," one of my first-invoices mixed with her grub and about a small karda.*`. The 3 autonomous 4-beat re-encoded rollouts (generated beat re-encoded through the frozen AE before the next CFM step, CFG 1.5, beam=4 decoder) are in `eval.json` under `rollouts` (conversations 20638, 9913, 18714; 4 beats each).
