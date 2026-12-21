from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Synthetic dialogue world
# ---------------------------------------------------------------------------

PLACES = ["harbor", "library", "garden", "station", "kitchen", "rooftop"]
KEEPSAKES = ["locket", "letter", "compass", "ring", "photograph", "key", "scarf", "notebook"]
CHARACTERS = ["mira", "theo", "june", "rowan", "sera", "elias"]
PAIRS = [
    ("mira", "theo"),
    ("june", "rowan"),
    ("sera", "elias"),
    ("mira", "june"),
    ("theo", "rowan"),
    ("sera", "theo"),
]
TRUSTS = ["wary", "steady", "devoted"]
MOODS = ["calm", "warm", "anxious", "angry"]
PROMISES = ["none", "pending", "kept"]
MOVES = ["ask", "reassure", "tease", "refuse", "reveal"]
INITIAL_TRUSTS = ["wary", "steady"]
INITIAL_PROMISES = ["none", "pending"]


@dataclass(frozen=True)
class CoreState:
    place: str
    keepsake: str
    pair: tuple[str, str]
    initial_trust: str
    initial_promise: str
    history: tuple[tuple[str, str, int], ...]  # (actor, move, template_id)
    actor: str
    listener: str
    trust: str
    mood: str
    promise: str
    last_move: str


def next_actor(pair: tuple[str, str], history: tuple[tuple[str, str, int], ...]) -> str:
    if not history:
        return pair[0]
    previous = history[-1][0]
    return pair[1] if previous == pair[0] else pair[0]


def step_fields(trust: str, promise: str, move: str) -> tuple[str, str, str]:
    """Deterministic transition for the state variables (mood, trust, promise)."""
    ti = TRUSTS.index(trust)
    if move == "ask":
        new_trust = trust
        new_promise = promise
        new_mood = "calm" if promise == "none" else "anxious"
    elif move == "reassure":
        new_trust = TRUSTS[min(ti + 1, len(TRUSTS) - 1)]
        new_promise = "kept" if promise in ("pending", "kept") else "pending"
        new_mood = "warm"
    elif move == "tease":
        new_trust = TRUSTS[max(ti - 1, 0)]
        new_promise = promise
        new_mood = "warm"
    elif move == "refuse":
        new_trust = TRUSTS[max(ti - 1, 0)]
        new_promise = "none"
        new_mood = "angry" if trust == "devoted" else "calm"
    elif move == "reveal":
        new_trust = TRUSTS[min(ti + 1, len(TRUSTS) - 1)]
        new_promise = promise
        new_mood = "anxious" if trust == "wary" else "calm"
    else:  # pragma: no cover - guarded by data generation
        raise ValueError(f"Unknown move: {move}")
    return new_mood, new_trust, new_promise


def make_state(
    place: str,
    keepsake: str,
    pair: tuple[str, str],
    initial_trust: str,
    initial_promise: str,
    history: list[tuple[str, str, int]] | tuple[tuple[str, str, int], ...],
) -> CoreState:
    if not history:
        raise ValueError("Every state needs at least one history turn")
    hist = tuple(history)
    trust = initial_trust
    promise = initial_promise
    mood = "calm"
    last_move = ""
    for idx, (actor, move, _) in enumerate(hist):
        expected = pair[0] if idx % 2 == 0 else pair[1]
        if actor != expected:
            raise ValueError(f"Turn {idx} must be spoken by {expected}, got {actor}")
        mood, trust, promise = step_fields(trust, promise, move)
        last_move = move
    actor = hist[-1][0]
    listener = pair[1] if actor == pair[0] else pair[0]
    return CoreState(
        place=place,
        keepsake=keepsake,
        pair=pair,
        initial_trust=initial_trust,
        initial_promise=initial_promise,
        history=hist,
        actor=actor,
        listener=listener,
        trust=trust,
        mood=mood,
        promise=promise,
        last_move=last_move,
    )


def transition(state: CoreState, move: str) -> CoreState:
    speaker = next_actor(state.pair, state.history)
    history = list(state.history) + [(speaker, move, _dummy_template(state, speaker, move))]
    return make_state(
        state.place,
        state.keepsake,
        state.pair,
        state.initial_trust,
        state.initial_promise,
        history,
    )


def _dummy_template(state: CoreState, actor: str, move: str) -> int:
    # Stable template choice for a semantic edge. Views later re-render freely.
    return (len(state.history) + MOVES.index(move)) % len(MOVE_TEMPLATES[move])


MOVE_TEMPLATES: dict[str, list[str]] = {
    "ask": [
        "Let me ask, {other}: is the {token} still here at the {place}?",
        "I must ask you, {other}, about the {token} here at the {place}.",
        "Here at the {place}, {other}, tell me: do you still want the {token}?",
        "My question is simple, {other}: why is the {token} at the {place}?",
    ],
    "reassure": [
        "I give you my word, {other}: the {token} is safe here at the {place}.",
        "Rest easy, {other}; I promise the {token} will stay with us at the {place}.",
        "You have my promise, {other}: nothing will harm the {token} here at the {place}.",
        "I reassure you, {other}: the {token} belongs here at the {place} with me.",
    ],
    "tease": [
        "Still clinging to that {token}, {other}? What a funny sight here at the {place}.",
        "I tease you, {other}: the {token} looks terrified of the {place}.",
        "Oh, {other}, carrying that {token} around the {place} is adorable.",
        "What a precious {token}, {other}; does it shiver every time we pass the {place}?",
    ],
    "refuse": [
        "No, {other}: I refuse to leave the {place}, and the {token} stays with me.",
        "I will not go with you, {other}; the {place} is where I stay, and the {token} remains here.",
        "Absolutely not, {other}: take the {token} away from the {place}, but I am staying behind.",
        "My answer is no, {other}; I refuse to abandon the {place} or hand over the {token}.",
    ],
    "reveal": [
        "I will reveal the truth, {other}: the {token} is why I came to the {place}.",
        "The secret is out, {other}: the {token} led me here to the {place}.",
        "I confess, {other}: I came to the {place} because of the {token}.",
        "Here is the truth about the {token}, {other}; it is the reason I reached the {place}.",
    ],
}

MOVE_MARKERS: dict[str, list[str]] = {
    "ask": ["let me ask", "must ask", "tell me", "my question"],
    "reassure": ["give you my word", "promise", "reassure", "rest easy"],
    "tease": ["clinging", "tease", "adorable", "precious"],
    "refuse": ["refuse", "will not", "absolutely not", "my answer is no"],
    "reveal": ["reveal", "secret", "confess", "truth"],
}


def render_turn(
    actor: str,
    other: str,
    move: str,
    place: str,
    token: str,
    template_id: int | None = None,
    rng: random.Random | None = None,
) -> tuple[str, int]:
    templates = MOVE_TEMPLATES[move]
    if template_id is None:
        if rng is None:
            raise ValueError("template_id or rng is required")
        template_id = rng.randrange(len(templates))
    template_id %= len(templates)
    body = templates[template_id].format(other=other, place=place, token=token)
    return f"{actor}: {body}", template_id


def render_preamble(state: CoreState) -> str:
    a, b = state.pair
    return (
        f"setting {state.place} keepsake {state.keepsake} cast {a} {b} "
        f"start trust {state.initial_trust} start promise {state.initial_promise}"
    )


def render_transcript(
    state: CoreState,
    rng: random.Random,
    last_template_id: int | None = None,
) -> tuple[str, str, int]:
    """Return (full transcript, last spoken line, last template id).

    Each call redraws the wording of *every* turn, so two transcript views of
    one state are independent surface realizations rather than a single text
    with a corruption.
    """
    lines = [render_preamble(state)]
    pair = state.pair
    last_line = ""
    last_tid = 0
    for idx, (actor, move, _) in enumerate(state.history):
        other = pair[1] if actor == pair[0] else pair[0]
        is_last = idx == len(state.history) - 1
        tid = last_template_id if (is_last and last_template_id is not None) else rng.randrange(len(MOVE_TEMPLATES[move]))
        line, tid = render_turn(actor, other, move, state.place, state.keepsake, tid)
        lines.append(line)
        if is_last:
            last_line, last_tid = line, tid
    return " ".join(lines), last_line, last_tid


def render_state_card(state: CoreState) -> str:
    return (
        f"state card place {state.place} keepsake {state.keepsake} speaker {state.actor} "
        f"listener {state.listener} trust {state.trust} mood {state.mood} "
        f"promise {state.promise} move {state.last_move}"
    )


def action_text(actor: str, move: str) -> str:
    return f"{actor} chooses to {move}."


def node_record(state: CoreState, split: str, node_id: int, rng: random.Random, dialogue_views: int) -> dict[str, Any]:
    card = render_state_card(state)
    views = [card]
    dialogue: list[dict[str, Any]] = []
    template_offset = rng.randrange(len(MOVE_TEMPLATES[state.last_move]))
    for j in range(dialogue_views):
        # Different last-turn templates are guaranteed: surface views should be
        # distinguishable, not accidental duplicates from random draws.
        tid = (template_offset + j) % len(MOVE_TEMPLATES[state.last_move])
        transcript, last_line, template_id = render_transcript(state, rng, last_template_id=tid)
        views.append(transcript)
        dialogue.append({"text": transcript, "turn": last_line, "template_id": template_id})
    return {
        "node_id": node_id,
        "split": split,
        "place": state.place,
        "keepsake": state.keepsake,
        "pair": list(state.pair),
        "actor": state.actor,
        "listener": state.listener,
        "trust": state.trust,
        "mood": state.mood,
        "promise": state.promise,
        "move": state.last_move,
        "initial_trust": state.initial_trust,
        "initial_promise": state.initial_promise,
        "history": [list(h) for h in state.history],
        "views": views,
        "dialogue_views": dialogue,
    }


def scene_pairs() -> list[tuple[str, str]]:
    """All 48 (place, keepsake) pairs, deterministically shuffled."""
    pairs = [(p, k) for p in PLACES for k in KEEPSAKES]
    random.Random(2026).shuffle(pairs)
    return pairs


def split_scene_pairs(seed: int = 2026) -> dict[str, list[tuple[str, str]]]:
    pairs = scene_pairs()
    random.Random(seed).shuffle(pairs)
    # 48 total -> 36 train / 6 val / 6 test. Every place and keepsake is seen
    # elsewhere in training, but these conjunctions are held out.
    return {"train": pairs[:36], "val": pairs[36:42], "test": pairs[42:48]}


def sample_root_state(split: str, rng: random.Random, split_seed: int = 2026) -> CoreState:
    scenes = split_scene_pairs(split_seed)[split]
    place, keepsake = rng.choice(scenes)
    pair = rng.choice(PAIRS)
    initial_trust = rng.choice(INITIAL_TRUSTS)
    initial_promise = rng.choice(INITIAL_PROMISES)
    length = rng.choice([1, 2, 3])
    history: list[tuple[str, str, int]] = []
    for idx in range(length):
        actor = pair[idx % 2]
        move = rng.choice(MOVES)
        history.append((actor, move, rng.randrange(len(MOVE_TEMPLATES[move]))))
    return make_state(place, keepsake, pair, initial_trust, initial_promise, history)


def universe_texts(dialogue_views: int = 4) -> list[str]:
    """All texts that can be passed to the word tokenizer."""
    texts = ["setting", "keepsake", "cast", "start", "trust", "promise", "state", "card"]
    texts += PLACES + KEEPSAKES + CHARACTERS + TRUSTS + MOODS + PROMISES + MOVES
    texts += ["none", "pending", "kept", "wary", "steady", "devoted", "calm", "warm", "anxious", "angry"]
    for move, templates in MOVE_TEMPLATES.items():
        for template in templates:
            texts.append(
                template.format(
                    other="theo", actor="mira", place="harbor", token="locket", move=move
                )
            )
    texts.append(render_state_card(make_state(
        "harbor", "locket", ("mira", "theo"), "wary", "none",
        [("mira", "ask", 0)],
    )))
    texts.append(render_preamble(make_state(
        "harbor", "locket", ("mira", "theo"), "wary", "none",
        [("mira", "ask", 0)],
    )))
    for move in MOVES:
        texts.append(action_text("mira", move))
        for tid in range(len(MOVE_TEMPLATES[move])):
            texts.append(render_turn("mira", "theo", move, "harbor", "locket", tid)[0])
    return texts


def generate_dataset(
    out_dir: str | Path,
    train_roots: int = 1200,
    val_roots: int = 120,
    test_roots: int = 120,
    dialogue_views: int = 4,
    seed: int = 0,
    split_seed: int = 2026,
) -> dict[str, Any]:
    """Write nodes.jsonl, edges.jsonl, meta.json and tokenizer.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Build and persist the tokenizer before rendering data, so a missing word
    # fails generation instead of silently becoming <unk>.
    from .tokenizer import WordTokenizer

    tokenizer = WordTokenizer.build(universe_texts(dialogue_views))

    nodes: list[dict[str, Any]] = []
    edges: list[dict[str, Any]] = []
    roots = {"train": train_roots, "val": val_roots, "test": test_roots}

    for split, count in roots.items():
        for _ in range(count):
            root_state = sample_root_state(split, rng, split_seed)
            root_id = len(nodes)
            nodes.append(node_record(root_state, split, root_id, rng, dialogue_views))
            speaker = next_actor(root_state.pair, root_state.history)
            for action_idx, move in enumerate(MOVES):
                # Candidate action is a semantic move by the next speaker.
                hist = list(root_state.history) + [(speaker, move, rng.randrange(len(MOVE_TEMPLATES[move])))]
                target_state = make_state(
                    root_state.place,
                    root_state.keepsake,
                    root_state.pair,
                    root_state.initial_trust,
                    root_state.initial_promise,
                    hist,
                )
                target_id = len(nodes)
                target_record = node_record(target_state, split, target_id, rng, dialogue_views)
                nodes.append(target_record)
                edges.append({
                    "edge_id": len(edges),
                    "split": split,
                    "context_id": root_id,
                    "target_id": target_id,
                    "action_idx": action_idx,
                    "actor": speaker,
                    "move": move,
                    "action_text": action_text(speaker, move),
                })

    # Sanity: no tokenizer OOV in the generated corpus.
    for node in nodes:
        tokenizer.encode_raw(" ".join(node["views"]))
        for dialog in node["dialogue_views"]:
            tokenizer.encode_raw(dialog["turn"])
    for edge in edges:
        tokenizer.encode_raw(edge["action_text"])

    tokenizer.save(out / "tokenizer.json")
    with (out / "nodes.jsonl").open("w") as f:
        for node in nodes:
            f.write(json.dumps(node) + "\n")
    with (out / "edges.jsonl").open("w") as f:
        for edge in edges:
            f.write(json.dumps(edge) + "\n")

    meta = {
        "format": "tiny_jepa_synthetic_dialogue_v1",
        "vocab_size": len(tokenizer),
        "dialogue_views": dialogue_views,
        "train_roots": train_roots,
        "val_roots": val_roots,
        "test_roots": test_roots,
        "nodes": len(nodes),
        "edges": len(edges),
        "splits": {split: sum(1 for n in nodes if n["split"] == split) for split in roots},
        "scene_pairs": {split: len(split_scene_pairs(split_seed)[split]) for split in roots},
        "seed": seed,
        "split_seed": split_seed,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta
