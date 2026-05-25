#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import MARKET_INPUTS_DIR, QA_RAG_PROCURED_DIR

DEFAULT_QUERIES = MARKET_INPUTS_DIR / "queries.json"
DEFAULT_KLOW = MARKET_INPUTS_DIR / "knowledge_low_v.json"
DEFAULT_KHIGH = MARKET_INPUTS_DIR / "knowledge_high_v.json"
DEFAULT_OUT_ROOT = QA_RAG_PROCURED_DIR
QA_RAG = "QA-RAG"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class Item:
    __slots__ = ("k_id", "bid", "score", "bid_per_score")
    def __init__(self, k_id: str, bid: float, score: float):
        self.k_id = k_id
        self.bid = float(bid)
        self.score = float(score)
        self.bid_per_score = self.bid / self.score


def greedy_additive_select(items: List[Item], B: float) -> Tuple[List[Item], Optional[Item]]:
    items_sorted = sorted(items, key=lambda it: (it.bid_per_score, it.bid, it.k_id))
    winners: List[Item] = []
    sum_score = 0.0
    for it in items_sorted:
        if it.bid_per_score <= B / (sum_score + it.score):
            winners.append(it)
            sum_score += it.score
        else:
            return winners, it
    return winners, None


def greedy_additive_payments(winners: List[Item], next_item: Optional[Item], B: float) -> Tuple[Dict[str, float], float]:
    if not winners:
        return {}, 0.0
    sum_score = float(sum(it.score for it in winners))
    price = min(float("inf") if next_item is None else float(next_item.bid_per_score), B / sum_score)
    pays = {it.k_id: round(float(it.score * price), 4) for it in winners}
    total = round(sum(pays.values()), 4)
    return pays, total


def safe_qid_filename(qid: str) -> str:
    s = qid.strip().replace(":", "_").replace("/", "_").replace("\\", "_")
    return re.sub(r"[^0-9A-Za-z._-]+", "_", s)


def clear_query_files(folder: Path) -> None:
    for p in folder.glob("query_*.json"):
        try:
            p.unlink()
        except Exception:
            pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--budgets", type=str, default="10,20,30")
    ap.add_argument("--out_root", type=str, default=str(DEFAULT_OUT_ROOT))
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]

    queries = load_json(DEFAULT_QUERIES)
    q_order: List[str] = []
    qmeta: Dict[str, Dict[str, Any]] = {}
    for r in queries:
        if isinstance(r, dict) and isinstance(r.get("q_id"), str) and isinstance(r.get("question"), str):
            qid = str(r["q_id"])
            q_order.append(qid)
            qmeta[qid] = {
                "q_id": qid,
                "question": r["question"],
                "gold_answer": r.get("gold_answer", ""),
                "options": r.get("options", {}) if isinstance(r.get("options"), dict) else {},
            }

    def load_knowledge_with_bids(path: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
        rows = load_json(path)
        bids: Dict[str, float] = {}
        texts: Dict[str, str] = {}
        for r in rows:
            if isinstance(r, dict) and isinstance(r.get("k_id"), str) and isinstance(r.get("bid"), (int, float)):
                bids[str(r["k_id"])] = float(r["bid"])
                texts[str(r["k_id"])] = str(r.get("text", "")) if isinstance(r.get("text", ""), str) else ""
        return bids, texts

    bids_low, texts_low = load_knowledge_with_bids(DEFAULT_KLOW)
    bids_high, texts_high = load_knowledge_with_bids(DEFAULT_KHIGH)
    k_ids = sorted(set(bids_low.keys()) & set(bids_high.keys()))

    def get_text(kid: str) -> str:
        return texts_low.get(kid, "") or texts_high.get(kid, "")

    def run_query(qid: str, cost_type: str, B: int) -> Dict[str, Any]:
        meta = qmeta[qid]
        bids = bids_low if cost_type == "low" else bids_high
        items = [Item(kid, bids[kid], 1.0) for kid in k_ids if bids.get(kid, float("inf")) <= B]
        winners, next_item = greedy_additive_select(items, float(B))
        payments, total_payment = greedy_additive_payments(winners, next_item, float(B))
        winners_full = [{
            "k_id": it.k_id,
            "text": get_text(it.k_id),
            "bid": round(float(bids[it.k_id]), 4),
            "score": 1.0,
            "bid_per_score": round(float(it.bid_per_score), 6),
            "v": 1.0,
            "ratio": round(float(it.bid_per_score), 6),
        } for it in winners]
        return {
            "q_id": meta["q_id"],
            "question": meta["question"],
            "gold_answer": meta["gold_answer"],
            "options": meta["options"],
            "winners": winners_full,
            "payments": payments,
            "total_payment": total_payment,
        }

    var_map = {"low": "0.25", "high": "4.0"}
    for cost_type in ["low", "high"]:
        for B in budgets:
            folder = out_root / f"var{var_map[cost_type]}_b{B}"
            folder.mkdir(parents=True, exist_ok=True)
            if args.overwrite:
                clear_query_files(folder)
            written = 0
            for qid in q_order:
                obj = run_query(qid, cost_type=cost_type, B=B)
                save_json(folder / f"query_{safe_qid_filename(qid)}.json", obj)
                written += 1
            print(f"[DONE] {folder} ({written} files)", file=sys.stderr)


if __name__ == "__main__":
    main()
