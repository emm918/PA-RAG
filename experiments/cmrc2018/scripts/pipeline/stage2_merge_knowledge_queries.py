#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
experiments/cmrc2018/scripts/merge_knowledge_queries.py

Merge per-passage outputs into dataset-level files, AND renumber IDs to be continuous.

DEFAULT:
- keep first N VALID passages (skipped ones do NOT count)
- renumber passage/k/q ids to be continuous
- rewrite evidence k_ids accordingly (old -> new)
- rewrite evidence strings (old k_id) -> objects [{"k_id": new_k_id, "text": ...}, ...]

NEW (requested; IMPORTANT DETAILS):
- Reorder ONLY the *assignment* of option TEXTs to labels A/B/C/D within each query,
  and update gold_answer accordingly.
- DO NOT reorder queries (question order stays exactly the same).
- Ensure that the JSON object "options" is ALWAYS emitted with keys in the order:
    A, B, C, D
  (i.e., insertion order is strictly A->B->C->D, NOT "target first".)
- Make correct-answer letter distribution across the dataset ~25% each.
- Make the assignment look random (shuffle target letters), reproducible via --seed.

Requirements:
- Python 3.8+
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import DATASET_DIR, MARKET_INPUTS_DIR, STAGING_DIR

# -------------------------
# Paths
# -------------------------
# Input roots (default)
INTERMEDIATE_DIR = STAGING_DIR
INPUT_K_DIR = INTERMEDIATE_DIR / "knowledge"  # knowledge_*.json
INPUT_Q_DIR = INTERMEDIATE_DIR / "queries"    # queries_*.json

# Output roots (default)
PROCESSED_DIR = MARKET_INPUTS_DIR
OUT_K_FILE = PROCESSED_DIR / "knowledge.json"
OUT_Q_FILE = PROCESSED_DIR / "queries.json"
# =========================


def load_json_safe(path: Path) -> Any:
    """Read JSON with warnings instead of crashing; returns None on failure."""
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] failed to read {path}: {e}", file=sys.stderr)
        return None


def save_json(path: Path, obj: Any) -> None:
    """Write JSON with UTF-8 and pretty indentation."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def list_indexed_files(dir_path: Path, prefix: str) -> List[Tuple[int, Path]]:
    """
    List files like {prefix}_*.json and parse the final index number.
    Example: knowledge_58.json -> 58
    """
    out: List[Tuple[int, Path]] = []
    for p in dir_path.glob(f"{prefix}_*.json"):
        try:
            i = int(p.stem.split("_")[-1])
            out.append((i, p))
        except Exception:
            continue
    out.sort(key=lambda x: x[0])
    return out


def _is_list_of_dict(x: Any) -> bool:
    """True iff x is a list and every element is a dict."""
    return isinstance(x, list) and all(isinstance(it, dict) for it in x)


def _options_has_abcd(options: Any) -> bool:
    return isinstance(options, dict) and all(k in options for k in ["A", "B", "C", "D"])


def rebalance_answer_letters_keep_query_order(
    queries: List[Dict[str, Any]],
    seed: int = 42,
) -> None:
    """
    In-place operation:

    - DO NOT reorder the query list (query order stays exactly the same).
    - ONLY permute option label assignment A/B/C/D *within each query* and update gold_answer.
    - Make correct-answer letters A/B/C/D approximately uniform across the whole dataset.
    - IMPORTANT: Ensure "options" dict is written with insertion order strictly A,B,C,D.

    How it works:
    1) Compute quotas for A/B/C/D (each ~= n/4, differ by at most 1).
    2) Build a target letter sequence of length n with exactly those quotas.
    3) Shuffle the target sequence (random-looking but reproducible with seed).
    4) For each query i:
       - Move the correct option TEXT to target letter.
       - Shuffle wrong option TEXTs and fill remaining letters.
       - Rebuild options in the fixed key order A,B,C,D (insertion order guaranteed).
    """
    letters = ["A", "B", "C", "D"]
    n = len(queries)
    if n == 0:
        return

    rng = random.Random(seed)

    # Quotas: distribute remainder to A, then B, then C, then D.
    base = n // 4
    extra = n % 4
    quota: Dict[str, int] = {L: base for L in letters}
    for L in letters[:extra]:
        quota[L] += 1

    # Build and shuffle the per-query target answer letters.
    target_seq: List[str] = []
    for L in letters:
        target_seq.extend([L] * quota[L])
    rng.shuffle(target_seq)

    # Apply targets query-by-query WITHOUT reordering queries.
    for i, q in enumerate(queries):
        options = q.get("options")
        gold = q.get("gold_answer")

        # Skip invalid entries safely.
        if not _options_has_abcd(options):
            continue
        if gold not in letters:
            continue

        target = target_seq[i]

        # Keep semantics: the correct TEXT stays correct, only its label changes.
        correct_text = str(options[gold])
        wrong_texts = [str(options[L]) for L in letters if L != gold]
        rng.shuffle(wrong_texts)

        # Assign texts to letters (mapping), then BUILD dict in A,B,C,D order.
        assigned: Dict[str, str] = {}
        assigned[target] = correct_text
        rest_letters = [L for L in letters if L != target]
        for L, t in zip(rest_letters, wrong_texts):
            assigned[L] = t

        # CRITICAL FIX: rebuild options with insertion order A,B,C,D ALWAYS.
        q["options"] = {
            "A": assigned["A"],
            "B": assigned["B"],
            "C": assigned["C"],
            "D": assigned["D"],
        }
        q["gold_answer"] = target


def merge_and_renumber(dataset_dir: Path, first_n_valid: int = 50, seed: int = 42) -> None:
    """
    Merge per-passage outputs under dataset_dir/staging_data into dataset_dir/market_inputs.

    - Keeps only the first_n_valid VALID passages (skipped ones do not count).
    - Renumbers passage IDs to passage_1, passage_2, ...
    - Renumbers k_id / q_id to be continuous within each new passage.
    - Rewrites evidence old_k_id -> new_k_id and attaches verbatim text.
    - Finally rebalances correct-answer letters by permuting options within each query
      (query order unchanged; options keys always A,B,C,D in that order).
    """
    # Derive input/output paths from the actual dataset_dir (so --dataset_dir override works).
    inter_k = dataset_dir / "staging_data" / "knowledge"
    inter_q = dataset_dir / "staging_data" / "queries"
    out_dir = dataset_dir / "market_inputs"
    out_k = out_dir / "knowledge.json"
    out_q = out_dir / "queries.json"

    k_files = list_indexed_files(inter_k, "knowledge")
    q_files = list_indexed_files(inter_q, "queries")

    k_map = {i: p for i, p in k_files}
    q_map = {i: p for i, p in q_files}
    all_indices = sorted(set(k_map.keys()) | set(q_map.keys()))

    merged_knowledge: List[Dict[str, Any]] = []
    merged_queries: List[Dict[str, Any]] = []

    new_passage_counter = 0
    kept_passage_count = 0

    for idx in all_indices:
        # Stop when we have enough VALID passages.
        if first_n_valid > 0 and kept_passage_count >= first_n_valid:
            break

        k_path = k_map.get(idx)
        q_path = q_map.get(idx)

        k_data = load_json_safe(k_path) if k_path else None
        q_data = load_json_safe(q_path) if q_path else None

        if k_data is None and q_data is None:
            continue

        if not _is_list_of_dict(k_data):
            if k_path:
                print(f"[WARN] {k_path} not list[dict], treat as empty", file=sys.stderr)
            k_data = []
        if not _is_list_of_dict(q_data):
            if q_path:
                print(f"[WARN] {q_path} not list[dict], treat as empty", file=sys.stderr)
            q_data = []

        # Skip passages that contribute nothing.
        if len(k_data) == 0 and len(q_data) == 0:
            print(f"[SKIP] index {idx} empty knowledge+queries", file=sys.stderr)
            continue

        # Assign new continuous passage id.
        new_passage_counter += 1
        new_pid = f"passage_{new_passage_counter}"

        # Build mapping old_k_id -> new_k_id, and new_k_id -> text.
        old_to_new_k: Dict[str, str] = {}
        newkid_to_text: Dict[str, str] = {}

        new_k_items: List[Dict[str, Any]] = []
        k_running = 0

        for item in k_data:
            text = item.get("text")
            if not isinstance(text, str) or not text.strip():
                continue

            old_kid = item.get("k_id")
            k_running += 1
            new_kid = f"{new_pid}:k{k_running}"

            if isinstance(old_kid, str) and old_kid.strip():
                old_to_new_k[old_kid] = new_kid

            newkid_to_text[new_kid] = text
            new_k_items.append({"k_id": new_kid, "text": text})

        # Renumber queries and rewrite evidence to include {k_id, text} objects.
        new_q_items: List[Dict[str, Any]] = []
        q_running = 0

        for q in q_data:
            question = q.get("question")
            options = q.get("options")
            gold = q.get("gold_answer")

            if not isinstance(question, str) or not question.strip():
                continue
            if not _options_has_abcd(options):
                continue
            if gold not in ["A", "B", "C", "D"]:
                continue

            q_running += 1
            new_qid = f"{new_pid}:q{q_running}"

            # Input evidence is a list of old k_id strings (or missing/invalid).
            ev_in = q.get("evidence", [])
            if not isinstance(ev_in, list):
                ev_in = []

            # Rewrite evidence: old_k_id -> new_k_id, then attach text.
            new_evidence: List[Dict[str, str]] = []
            seen = set()

            for e in ev_in:
                if not isinstance(e, str):
                    continue

                new_kid = old_to_new_k.get(e)
                if not new_kid or new_kid in seen:
                    continue

                txt = newkid_to_text.get(new_kid)
                if not isinstance(txt, str) or not txt.strip():
                    continue

                new_evidence.append({"k_id": new_kid, "text": txt})
                seen.add(new_kid)

                # Keep at most 3 evidence items.
                if len(new_evidence) >= 3:
                    break

            # IMPORTANT: preserve options keys in A,B,C,D order at creation time too.
            new_q_items.append(
                {
                    "q_id": new_qid,
                    "question": question,
                    "options": {
                        "A": str(options["A"]),
                        "B": str(options["B"]),
                        "C": str(options["C"]),
                        "D": str(options["D"]),
                    },
                    "gold_answer": gold,
                    "evidence": new_evidence,
                }
            )

        # If after cleaning we still have nothing, rollback the passage counter and skip.
        if len(new_k_items) == 0 and len(new_q_items) == 0:
            new_passage_counter -= 1
            print(f"[SKIP] index {idx} produced no valid items after cleaning", file=sys.stderr)
            continue

        merged_knowledge.extend(new_k_items)
        merged_queries.extend(new_q_items)

        kept_passage_count += 1
        print(
            f"[OK] kept {kept_passage_count}/{first_n_valid if first_n_valid > 0 else 'all'} "
            f"from index {idx} -> {new_pid}: knowledge {len(new_k_items)}, queries {len(new_q_items)}",
            file=sys.stderr,
        )

    # Balance correct-answer letters by permuting option TEXT assignment inside each query only.
    # Query order remains unchanged. Options keys are ALWAYS output in A,B,C,D insertion order.
    rebalance_answer_letters_keep_query_order(merged_queries, seed=seed)

    save_json(out_k, merged_knowledge)
    save_json(out_q, merged_queries)

    print(f"[DONE] kept valid passages: {kept_passage_count}", file=sys.stderr)
    print(f"[DONE] wrote {out_k} ({len(merged_knowledge)} items)", file=sys.stderr)
    print(f"[DONE] wrote {out_q} ({len(merged_queries)} queries)", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset_dir",
        type=str,
        default="",
        help="Defaults to experiments/cmrc2018/ inferred from __file__",
    )
    ap.add_argument(
        "--first_n",
        type=int,
        default=50,
        help="Keep only first N VALID passages (skipped ones do NOT count). 0 = all",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for option text re-assignment (query order unchanged).",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir).resolve() if args.dataset_dir else DATASET_DIR
    merge_and_renumber(dataset_dir=dataset_dir, first_n_valid=args.first_n, seed=args.seed)


if __name__ == "__main__":
    main()






