#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import DATASET_DIR, MARKET_INPUTS_DIR

DEFAULT_KNOWLEDGE_FILE = MARKET_INPUTS_DIR / "knowledge.json"
DEFAULT_OUT_FILE = MARKET_INPUTS_DIR / "kid_holder_mapping.json"


def load_json(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def make_holder_mapping(knowledge_items: Any, holder_prefix: str = "holder") -> List[Dict[str, str]]:
    if not isinstance(knowledge_items, list):
        raise ValueError("knowledge.json must be a JSON list.")

    mapping: List[Dict[str, str]] = []
    seen_kids = set()

    for item in knowledge_items:
        if not isinstance(item, dict):
            continue
        k_id = item.get("k_id")
        if not isinstance(k_id, str) or not k_id.strip():
            continue
        if k_id in seen_kids:
            raise ValueError(f"Duplicate k_id found: {k_id}")
        seen_kids.add(k_id)
        mapping.append({"k_id": k_id, "holder_id": f"{holder_prefix}_{len(mapping) + 1}"})

    return mapping


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knowledge_file", type=str, default="")
    ap.add_argument("--out_file", type=str, default="")
    ap.add_argument("--holder_prefix", type=str, default="holder")
    ap.add_argument("--print_paths", action="store_true")
    args = ap.parse_args()

    knowledge_file = Path(args.knowledge_file).resolve() if args.knowledge_file else DEFAULT_KNOWLEDGE_FILE
    out_file = Path(args.out_file).resolve() if args.out_file else DEFAULT_OUT_FILE

    if args.print_paths:
        print("DATASET_DIR     =", DATASET_DIR)
        print("knowledge_file  =", knowledge_file)
        print("out_file        =", out_file)
        return

    try:
        knowledge_items = load_json(knowledge_file)
        mapping = make_holder_mapping(knowledge_items=knowledge_items, holder_prefix=args.holder_prefix)
        save_json(out_file, mapping)
    except Exception as e:
        print(f"[ERROR] failed to create holder mapping: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"[DONE] read {knowledge_file}", file=sys.stderr)
    print(f"[DONE] wrote {out_file} ({len(mapping)} mappings)", file=sys.stderr)


if __name__ == "__main__":
    main()

