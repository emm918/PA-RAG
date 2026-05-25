#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
experiments/cmrc2018/scripts/make_queries_only.py

Convert queries.json to queries_only.json.

Reads:
  experiments/cmrc2018/market_inputs/queries.json

Writes:
  experiments/cmrc2018/market_inputs/queries_original.json

Output format (each item):
  {
    "q_id": "...",
    "question": ["..."]
  }

"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import MARKET_INPUTS_DIR

# -------------------------
# Paths
# -------------------------
IN_QUERIES = MARKET_INPUTS_DIR / "queries.json"
OUT_ORIGINAL = MARKET_INPUTS_DIR / "queries_only.json"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    rows = load_json(IN_QUERIES)

    if not isinstance(rows, list):
        raise ValueError("queries.json must be a JSON list")

    results: List[Dict[str, Any]] = []
    skipped = 0

    for r in rows:
        if not isinstance(r, dict):
            skipped += 1
            continue

        q_id = r.get("q_id")
        question = r.get("question")

        if not isinstance(q_id, str) or not isinstance(question, str):
            skipped += 1
            continue

        question = question.strip()
        if not question:
            skipped += 1
            continue

        results.append(
            {
                "q_id": q_id,
                "question": [question],  # IMPORTANT: list with ONE element
            }
        )

    save_json(OUT_ORIGINAL, results)

    print(
        f"[DONE] wrote {OUT_ORIGINAL}\n"
        f"       total={len(results)} skipped={skipped}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()






