from __future__ import annotations

import argparse
from pathlib import Path

from .world import generate_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic branching dialogue world")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-roots", type=int, default=1200)
    parser.add_argument("--val-roots", type=int, default=120)
    parser.add_argument("--test-roots", type=int, default=120)
    parser.add_argument("--dialogue-views", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-seed", type=int, default=2026)
    args = parser.parse_args()
    meta = generate_dataset(
        args.out,
        train_roots=args.train_roots,
        val_roots=args.val_roots,
        test_roots=args.test_roots,
        dialogue_views=args.dialogue_views,
        seed=args.seed,
        split_seed=args.split_seed,
    )
    import json

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
