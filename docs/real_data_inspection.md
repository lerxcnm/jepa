# Real-data inspection and MarianMT benchmark

Date: 2026-12-20. GPU: RTX 3080 10 GB. Dataset revisions from the HF API at inspection time.

## Dataset files and schemas

### `chimbiwide/RolePlay-NPCv2` (Apache-2.0)

- Source file: `data/raw/npcv2/RolePlay-NPC.jsonl` (HF size 446,500,601 bytes / 425.8 MiB).
- Local line count: 30,252; **30,251 valid JSON objects, 1 invalid line**, no blank lines.
- Each object has only top-level key `messages`, a list of `{role: string, content: string}`.
- Roles over all messages: `user` 526,806; `assistant` 524,153; `model` 17,964; `system` 9,736. Total 1,078,659.
- 9,736 conversations begin with a `system` message (median 422 words, max 21,447). 1,996 conversations use role `model` for the responder. Both need explicit normalization or filtering decisions.
- 29,999 conversations contain at least one adjacent `user -> assistant/model` pair; total adjacent pairs 521,654.
- Messages of 5–100 words across all roles/positions: 873,326.
- Clean candidate **target** turns (`assistant` or `model` immediately following `user`, 5–100 words, ≤2,000 chars): **439,814**.
- Median message length is 45 words; 90th percentile 122; max 21,447.
- Safety: dataset card warns of highly NSFW content. Read locally; do not dump raw text to logs.

### `lemonilia/LimaRP` (Apache-2.0)

- Archive: `data/raw/limarp/LimaRP-20231109.7z` (11,235,428 bytes, password `LimaRP`).
- Extracted under `data/raw/limarp/extracted/lima-erp/`: 2,003 YAML files under `data/data-short` (15 MiB) and `data/data-long` (26 MiB).
- All 2,003 YAML files parse. Each has keys: `url` (str), `persona` (dict keyed `<FIRST>`/`<SECOND>`), `names` (same two keys), `scenario` (str), `content` (None or str safety tags), `conversation` (list of `{name, text}`).
- Conversation list per file: min 3, median 13, p90 25, max 96 messages. 29,828 total turns.
- Placeholder speakers are always exactly `<FIRST>` and `<SECOND>`.
- Turn words: min 1, median 167, p90 346, max 1,292. Turns in the 5–100-word window: **5,828** (19.5%).
- Scenario median 108 words (max 218); persona median 79 words (max 171).
- Safety: human ERP from 18+ forums; `content` tags can be used for filtering. Do not dump raw text to logs.

## Dependency note

A `.venv` was created with `uv` because the system Python had no pip. It uses Python 3.12 and installs Transformers 5.27.1, Datasets 5.2.0, SentencePiece 0.2.3 and PyTorch 2.16 (CUDA available). Transformers 5.27.1 ignores `weights_only=False` when loading legacy `.bin` files directly; the benchmark loads the official Marian checkpoints via `torch.load(path, weights_only=False)` and ties the missing `lm_head.weight` to the shared embedding.

## MarianMT 500-turn round-trip speed

Sample: 500 deterministic random eligible NPCv2 turns (`assistant/model` following `user`, 5–100 words, ≤2,000 chars), median 57 words, p90 91. Settings: FP16, batch 64, greedy (`num_beams=1`), max 256 tokens, model files cached before timing. Warm-up excluded.

| Pair | Forward 500 | Back 500 | Round-trip 500 | ms/turn (round-trip) | Turns/s |
|---|---:|---:|---:|---:|---:|
| EN→DE→EN | 16.99 s | 15.58 s | **32.57 s** | 65.1 | 30.7 |
| EN→FR→EN | 18.38 s | 18.16 s | **36.54 s** | 73.1 | 27.4 |

Combined both round-trips: **69.11 s / 500 turns = 138.2 ms/turn**, about **7.2 turns/s**.

Projection on one GPU (sequential directions, excluding loads and preprocessing): 25,000 turns ≈ **57.6 min**; 30,000 turns ≈ **69.1 min**. Model load overhead was 31 s + 45 s for the two pairs.

Round-trip lexical sanity on the same 500 (greedy, not used for training yet):

| Pair | Mean unigram F1 | Median F1 | Mean len(back)/len(orig) | Exact casefold matches | Empty |
|---|---:|---:|---:|---:|---:|
| EN→DE→EN | 0.771 | 0.796 | 0.942 | 0.000 | 0 |
| EN→FR→EN | 0.731 | 0.761 | 0.910 | 0.002 | 0 |

The round-trips are not copies (good for independent views) and not empty; they lose some lexical detail.

## Open decisions before full preprocessing

- Normalize `model` → `assistant` and exclude `system` from target/render views (or keep system only as optional decoder style/context).
- Define target sampling: likely preceding dialogue prefix as context and an `assistant/model` target turn with 5–100 words; verify whether user turns should also be targets.
- LimaRP's 5–100-word window yields only 5,828 turns, enough for eval but select targeting/speaker rules consistently with NPCv2.
- Decide whether original + 2 back-translations is enough as 3 views or whether view lengths need clipping/masking per good-view recipe; benchmark suggests ~58–69 min for both MC round-trips at 25–30k turns.
