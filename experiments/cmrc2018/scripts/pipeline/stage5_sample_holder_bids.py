#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
experiments/cmrc2018/scripts/make_knowledge_bids.py

Convert knowledge.json -> knowledge_low_v.json and knowledge_high_v.json
by adding a "bid" field sampled from Normal(mu=5, sigma),
with rejection sampling until bid > 0.

Reads:
  experiments/cmrc2018/market_inputs/knowledge.json

Writes:
  experiments/cmrc2018/market_inputs/knowledge_low_v.json
  experiments/cmrc2018/market_inputs/knowledge_high_v.json

Design choices:
- mu = 5.0
- low variance:  sigma = 0.5  (var = 0.25)
- high variance: sigma = 2.0  (var = 4.0)
- SAME random seed (42) for both low/high to isolate variance effect

Properties:
- bids are strictly positive
- preserves input order
- reproducible
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import MARKET_INPUTS_DIR


# -------------------------
# Paths
# -------------------------
IN_KNOWLEDGE = MARKET_INPUTS_DIR / "knowledge.json"
OUT_LOW = MARKET_INPUTS_DIR / "knowledge_low_v.json"
OUT_HIGH = MARKET_INPUTS_DIR / "knowledge_high_v.json"


# -------------------------
# Utils
# -------------------------
def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def sample_positive_normal(
    rng: np.random.Generator,
    mu: float,
    sigma: float,
    max_tries: int = 10_000,
) -> float:
    """
    Sample from Normal(mu, sigma) with rejection sampling until > 0.
    """
    for _ in range(max_tries):
        x = float(rng.normal(mu, sigma))
        if x > 0.0:
            return x
    raise RuntimeError(
        f"Failed to sample positive bid after {max_tries} tries "
        f"(mu={mu}, sigma={sigma})"
    )


def add_bids(
    rows: List[Dict[str, Any]],
    rng: np.random.Generator,
    mu: float,
    sigma: float,
    round_digits: int,
) -> List[Dict[str, Any]]:
    """
    Return a new list with the same items plus a 'bid' field.
    """
    out: List[Dict[str, Any]] = []
    for r in rows:
        bid = sample_positive_normal(rng, mu=mu, sigma=sigma)
        if round_digits >= 0:
            bid = float(round(bid, round_digits))
        new_r = dict(r)  # shallow copy
        new_r["bid"] = bid
        out.append(new_r)
    return out


# -------------------------
# Main
# -------------------------
def main() -> None:
    ap = argparse.ArgumentParser()

    ap.add_argument("--in_path", type=str, default=str(IN_KNOWLEDGE))
    ap.add_argument("--out_low", type=str, default=str(OUT_LOW))
    ap.add_argument("--out_high", type=str, default=str(OUT_HIGH))

    ap.add_argument("--mu", type=float, default=5.0)
    ap.add_argument(
        "--sigma_low",
        type=float,
        default=0.5,
        help="low variance sigma (default 0.5 => var 0.25)",
    )
    ap.add_argument(
        "--sigma_high",
        type=float,
        default=2.0,
        help="high variance sigma (default 2.0 => var 4.0)",
    )

    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed (same seed used for low/high)",
    )
    ap.add_argument(
        "--round_digits",
        type=int,
        default=6,
        help="Round bid to N digits; set <0 to disable rounding",
    )

    args = ap.parse_args()

    if args.sigma_low <= 0 or args.sigma_high <= 0:
        raise ValueError("sigma_low and sigma_high must be > 0")

    rows = load_json(Path(args.in_path))
    if not isinstance(rows, list):
        raise ValueError("knowledge.json must be a JSON list")
    if not all(isinstance(x, dict) for x in rows):
        raise ValueError("knowledge.json must be a list of objects")

    # SAME seed for both low/high
    rng_low = np.random.default_rng(args.seed)
    rng_high = np.random.default_rng(args.seed)

    low_rows = add_bids(
        rows=rows,
        rng=rng_low,
        mu=args.mu,
        sigma=args.sigma_low,
        round_digits=args.round_digits,
    )

    high_rows = add_bids(
        rows=rows,
        rng=rng_high,
        mu=args.mu,
        sigma=args.sigma_high,
        round_digits=args.round_digits,
    )

    save_json(Path(args.out_low), low_rows)
    save_json(Path(args.out_high), high_rows)

    print(
        "[DONE]\n"
        f"  input:     {Path(args.in_path)} ({len(rows)} items)\n"
        f"  low out:   {Path(args.out_low)}  mu={args.mu} sigma={args.sigma_low} var={args.sigma_low**2}\n"
        f"  high out:  {Path(args.out_high)} mu={args.mu} sigma={args.sigma_high} var={args.sigma_high**2}\n"
        f"  seed:      {args.seed} (same seed for both)\n",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()






