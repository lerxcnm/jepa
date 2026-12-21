from __future__ import annotations

import re
from typing import Any

from .world import MOVE_MARKERS, MOVES


def detect_move(text: str) -> str | None:
    """Detect the speech-act marker used by the synthetic renderer."""
    lowered = text.lower()
    found = [move for move in MOVES if any(marker in lowered for marker in MOVE_MARKERS[move])]
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        # Prefer the marker that occurs first; generated templates only use one.
        positions = {
            move: min(lowered.find(marker) for marker in MOVE_MARKERS[move] if marker in lowered)
            for move in found
        }
        return min(found, key=lambda move: positions[move])
    return None


def has_word(text: str, word: str) -> bool:
    tokens = [t for t in re.findall(r"[a-z0-9]+|[^\sa-z0-9]", text.lower())]
    return word in tokens


def score_generation(text: str, target_node: dict[str, Any]) -> dict[str, Any]:
    """Score semantic content only; wording is free to vary."""
    place_ok = has_word(text, target_node["place"])
    keepsake_ok = has_word(text, target_node["keepsake"])
    detected_move = detect_move(text)
    move_ok = detected_move == target_node["move"]
    return {
        "place": bool(place_ok),
        "keepsake": bool(keepsake_ok),
        "move": bool(move_ok),
        "detected_move": detected_move,
        "joint": bool(place_ok and keepsake_ok and move_ok),
    }


def aggregate_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"place": 0.0, "keepsake": 0.0, "move": 0.0, "joint": 0.0, "n": 0}
    out = {key: sum(float(r[key]) for r in rows) / len(rows) for key in ("place", "keepsake", "move", "joint")}
    out["n"] = len(rows)
    return out


def state_labels(node: dict[str, Any]) -> dict[str, str]:
    return {
        "place": node["place"],
        "keepsake": node["keepsake"],
        "actor": node["actor"],
        "trust": node["trust"],
        "mood": node["mood"],
        "promise": node["promise"],
        "move": node["move"],
    }
