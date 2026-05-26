#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Budgeted standard RAG procurement runner.

This script implements BS-RAG from the paper: a relevance-first reference that
ranks knowledge assets by query-dependent preview score, purchases affordable
assets greedily, and pays reported bids. It is not incentive compatible and is
used only as an idealized reference baseline.

Inputs (precomputed):
- market_inputs/queries.json
- market_inputs/queries_embeddings.json
- market_inputs/knowledge_low_v.json / market_inputs/knowledge_high_v.json
  (low/high cost variance; must contain bid; may contain text)
- market_inputs/knowledge_embeddings.json

Outputs (under bs_rag_procured_items/):
- var{0.25|4.0}_b{B}/query_{qid}.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import BS_RAG_PROCURED_DIR, MARKET_INPUTS_DIR


# =============================
# Paths
# =============================
DEFAULT_QUERIES = MARKET_INPUTS_DIR / "queries.json"
DEFAULT_QEMB = MARKET_INPUTS_DIR / "queries_embeddings.json"
DEFAULT_KLOW = MARKET_INPUTS_DIR / "knowledge_low_v.json"
DEFAULT_KHIGH = MARKET_INPUTS_DIR / "knowledge_high_v.json"
DEFAULT_KEMB = MARKET_INPUTS_DIR / "knowledge_embeddings.json"

# output root folder (NOT market_inputs/)
DEFAULT_OUT_ROOT = BS_RAG_PROCURED_DIR

BS_RAG = "BS-RAG"


# =============================
# IO helpers
# =============================
def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =============================
# Embedding helpers
# =============================
def _is_embedding(x: Any) -> bool:
    return isinstance(x, list) and len(x) > 0 and all(isinstance(v, (int, float)) for v in x)


def normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def normalize_vec(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n == 0 else v / n


# =============================
# Similarity + valuation mappings
# =============================
def cosine_sim_matrix(q: np.ndarray, docs: np.ndarray) -> np.ndarray:
    # both normalized
    return docs @ q


def thresholded_cosine_values(cos: np.ndarray, alpha: float) -> np.ndarray:
    return np.where(cos >= alpha, cos, 0.0).astype(np.float32)


# =============================
# Pay-as-bid purchasing rule
# =============================
def greedy_similarity_purchase_skip(
    idxs: np.ndarray,
    scores: np.ndarray,
    bids: np.ndarray,
    B: float,
) -> List[int]:
    """
    Sort by score desc, then iterate:
      buy if spent + bid <= budget, else skip and continue.
    Return chosen indices (aligned with k_ids / bids arrays).
    """
    order = sorted(
        idxs.tolist(),
        key=lambda i: (-float(scores[i]), float(bids[i]), int(i)),
    )

    chosen: List[int] = []
    spent = 0.0
    for i in order:
        c = float(bids[i])
        if spent + c <= B + 1e-12:
            chosen.append(i)
            spent += c
        # else: skip
    return chosen


def payments_equal_bid(
    chosen_indices: List[int],
    k_ids: List[str],
    bid_arr: np.ndarray,
    internal_digits: int = 8,
    output_digits: int = 4,
) -> Tuple[Dict[str, float], float]:
    """
    payments[k_id] = bid, with rounding rules:
    - internal round to internal_digits
    - output round to output_digits
    """
    payments_internal: Dict[str, float] = {}
    total_internal = 0.0

    for i in chosen_indices:
        kid = k_ids[i]
        bid = float(bid_arr[i])
        p = round(bid, internal_digits)
        payments_internal[kid] = float(p)
        total_internal += float(p)

    total_internal = float(round(total_internal, internal_digits))

    payments_out = {k: float(round(v, output_digits)) for k, v in payments_internal.items()}
    total_out = float(round(total_internal, output_digits))
    return payments_out, total_out


# =============================
# Utilities
# =============================
def safe_qid_filename(qid: str) -> str:
    # Windows-safe: ':' '/' etc.
    s = qid.strip().replace(":", "_").replace("/", "_").replace("\\", "_")
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", s)
    return s


def clear_query_files(folder: Path) -> None:
    for p in folder.glob("query_*.json"):
        try:
            p.unlink()
        except Exception:
            pass


# =============================
# Main
# =============================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true", help="Delete existing query_*.json in each output folder first")
    ap.add_argument("--budgets", type=str, default="10,20,30")
    ap.add_argument("--thresholds", type=str, default="0.4")
    args = ap.parse_args()

    out_root = DEFAULT_OUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)

    budgets = [int(x.strip()) for x in args.budgets.split(",") if x.strip()]
    thresholds_in = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    allowed_alphas = {0.4}
    thresholds = [float(t) for t in thresholds_in if float(t) in allowed_alphas]
    if not thresholds:
        thresholds = [0.4]

    # -------------------------
    # Load queries metadata
    # -------------------------
    queries = load_json(DEFAULT_QUERIES)
    if not isinstance(queries, list):
        raise ValueError("queries.json must be a list")

    q_order: List[str] = []
    qmeta: Dict[str, Dict[str, Any]] = {}
    for r in queries:
        if not isinstance(r, dict):
            continue
        qid = r.get("q_id")
        qtext = r.get("question")
        if isinstance(qid, str) and isinstance(qtext, str):
            q_order.append(qid)
            qmeta[qid] = {
                "q_id": qid,
                "question": qtext,
                "gold_answer": r.get("gold_answer", ""),
                "options": r.get("options", {}) if isinstance(r.get("options", {}), dict) else {},
            }

    if not qmeta:
        raise ValueError("No valid queries found (need q_id + question)")

    # -------------------------
    # Load query embeddings (precomputed)
    # -------------------------
    qemb_rows = load_json(DEFAULT_QEMB)
    if not isinstance(qemb_rows, list):
        raise ValueError("queries_embeddings.json must be a list")

    qvecs: Dict[str, np.ndarray] = {}
    for r in qemb_rows:
        if not isinstance(r, dict):
            continue
        qid = r.get("q_id")
        emb = r.get("embedding")
        if isinstance(qid, str) and _is_embedding(emb):
            qvecs[qid] = normalize_vec(np.array(emb, dtype=np.float32))

    if not qvecs:
        raise ValueError("No query embeddings found (need q_id + embedding)")

    # -------------------------
    # Load knowledge low/high (bids + text)
    # -------------------------
    def load_knowledge_with_bids(path: Path) -> Tuple[Dict[str, float], Dict[str, str]]:
        rows = load_json(path)
        if not isinstance(rows, list):
            raise ValueError(f"{path} must be a list")
        bids: Dict[str, float] = {}
        texts: Dict[str, str] = {}
        for r in rows:
            if not isinstance(r, dict):
                continue
            kid = r.get("k_id")
            bid = r.get("bid")
            text = r.get("text", "")
            if isinstance(kid, str) and isinstance(bid, (int, float)):
                bids[kid] = float(bid)
                texts[kid] = text if isinstance(text, str) else ""
        if not bids:
            raise ValueError(f"No bids in {path} (need k_id + bid)")
        return bids, texts

    bids_low, texts_low = load_knowledge_with_bids(DEFAULT_KLOW)
    bids_high, texts_high = load_knowledge_with_bids(DEFAULT_KHIGH)

    # Prefer text from low if present, else high
    def get_text(kid: str) -> str:
        t = texts_low.get(kid, "")
        if t:
            return t
        return texts_high.get(kid, "")

    # -------------------------
    # Load knowledge embeddings and align with both low/high bids
    # -------------------------
    kemb_rows = load_json(DEFAULT_KEMB)
    if not isinstance(kemb_rows, list):
        raise ValueError("knowledge_embeddings.json must be a list")

    k_ids: List[str] = []
    k_vecs: List[List[float]] = []
    for r in kemb_rows:
        if not isinstance(r, dict):
            continue
        kid = r.get("k_id")
        emb = r.get("embedding")
        if isinstance(kid, str) and _is_embedding(emb):
            if kid in bids_low and kid in bids_high:
                k_ids.append(kid)
                k_vecs.append([float(x) for x in emb])

    if not k_ids:
        raise ValueError("No overlap between knowledge_embeddings and both low/high bids")

    doc_mat = normalize_rows(np.array(k_vecs, dtype=np.float32))
    costs_low = np.array([bids_low[k] for k in k_ids], dtype=np.float32)
    costs_high = np.array([bids_high[k] for k in k_ids], dtype=np.float32)

    # dimension check
    d = doc_mat.shape[1]
    for qid, v in qvecs.items():
        if v.shape[0] != d:
            raise ValueError(f"Dim mismatch: query {qid} dim {v.shape[0]} vs knowledge dim {d}")

    # -------------------------
    # Run a single query under a setting
    # -------------------------
    def run_query(qid: str, cost_type: str, B: int, alpha: float) -> Dict[str, Any]:
        meta = qmeta[qid]

        qv = qvecs.get(qid)
        if qv is None:
            return {
                "q_id": meta["q_id"],
                "question": meta["question"],
                "gold_answer": meta["gold_answer"],
                "options": meta["options"],
                "winners": [],
                "payments": {},
                "total_payment": 0.0,
            }

        cos = cosine_sim_matrix(qv, doc_mat)
        preview_scores = thresholded_cosine_values(cos, float(alpha))
        mask = preview_scores > 0

        idxs = np.where(mask)[0]
        if idxs.size == 0:
            return {
                "q_id": meta["q_id"],
                "question": meta["question"],
                "gold_answer": meta["gold_answer"],
                "options": meta["options"],
                "winners": [],
                "payments": {},
                "total_payment": 0.0,
            }

        bid_arr = costs_low if cost_type == "low" else costs_high

        # ranking score = cosine similarity (desc)
        scores = cos.astype(np.float32)

        chosen = greedy_similarity_purchase_skip(idxs=idxs, scores=scores, bids=bid_arr, B=float(B))
        if not chosen:
            return {
                "q_id": meta["q_id"],
                "question": meta["question"],
                "gold_answer": meta["gold_answer"],
                "options": meta["options"],
                "winners": [],
                "payments": {},
                "total_payment": 0.0,
            }

        payments, total_payment = payments_equal_bid(
            chosen_indices=chosen,
            k_ids=k_ids,
            bid_arr=bid_arr,
            internal_digits=8,
            output_digits=4,
        )

        winners_full: List[Dict[str, Any]] = []
        for i in chosen:
            kid = k_ids[i]
            bid = float(bid_arr[i])
            score = float(preview_scores[i])

            winners_full.append(
                {
                    "k_id": kid,
                    "text": get_text(kid),
                    "bid": round(float(bid), 4),
                    "score": round(float(score), 6),
                    "bid_per_score": round(float(bid / score), 6) if score > 0 else None,
                    "v": round(float(score), 6),
                    "ratio": round(float(bid / score), 6) if score > 0 else None,
                }
            )

        return {
            "q_id": meta["q_id"],
            "question": meta["question"],
            "gold_answer": meta["gold_answer"],
            "options": meta["options"],
            "winners": winners_full,
            "payments": payments,
            "total_payment": total_payment,
        }

    # -------------------------
    # Write folders
    # -------------------------
    var_map = {"low": "0.25", "high": "4.0"}
    for cost_type in ["low", "high"]:
        for B in budgets:
            for alpha in thresholds:
                folder = out_root / f"var{var_map[cost_type]}_b{B}"
                folder.mkdir(parents=True, exist_ok=True)
                if args.overwrite:
                    clear_query_files(folder)

                written = 0
                for qid in q_order:
                    if qid not in qmeta:
                        continue
                    obj = run_query(qid, cost_type=cost_type, B=B, alpha=float(alpha))
                    fname = folder / f"query_{safe_qid_filename(qid)}.json"
                    save_json(fname, obj)
                    written += 1

                print(f"[DONE] {folder} ({written} files)", file=sys.stderr)


if __name__ == "__main__":
    main()







