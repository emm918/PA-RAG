#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests  # type: ignore
except Exception:
    requests = None  # type: ignore

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.experiment_paths import MARKET_INPUTS_DIR

IN_PATH = MARKET_INPUTS_DIR / "knowledge.json"
OUT_PATH = MARKET_INPUTS_DIR / "knowledge_embeddings.json"
DEFAULT_EMB_MODEL = "dengcao/Qwen3-Embedding-0.6B:Q8_0"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def _is_embedding(x: Any) -> bool:
    return isinstance(x, list) and len(x) > 0 and all(isinstance(v, (int, float)) for v in x)


def ollama_embed_one(base_url: str, model: str, text: str, retries: int, timeout: int) -> Optional[List[float]]:
    if requests is None:
        raise RuntimeError("requests not installed. pip install requests")

    text = text.strip()
    if not text:
        return None

    base_url = base_url.rstrip("/")
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            r1 = requests.post(
                f"{base_url}/api/embeddings",
                json={"model": model, "prompt": text},
                timeout=timeout,
            )
            if r1.status_code == 200:
                emb = r1.json().get("embedding")
                if _is_embedding(emb):
                    return [float(v) for v in emb]
                raise ValueError("Invalid embedding shape from /api/embeddings")

            r2 = requests.post(
                f"{base_url}/api/embed",
                json={"model": model, "input": [text]},
                timeout=timeout,
            )
            if r2.status_code == 200:
                embs = r2.json().get("embeddings")
                if isinstance(embs, list) and len(embs) == 1 and _is_embedding(embs[0]):
                    return [float(v) for v in embs[0]]
                raise ValueError("Invalid embedding shape from /api/embed")

            raise RuntimeError(f"Ollama HTTP error: /api/embeddings={r1.status_code}, /api/embed={r2.status_code}")
        except Exception as e:
            last_err = e
            time.sleep(min(2**attempt, 20))

    print(f"[WARN] embedding failed after retries. Last error: {last_err}", file=sys.stderr)
    return None


def _worker(
    pos: int,
    k_id: str,
    text: str,
    ollama_url: str,
    emb_model: str,
    retries: int,
    timeout: int,
) -> Tuple[int, str, Optional[List[float]], Optional[str]]:
    try:
        emb = ollama_embed_one(ollama_url, emb_model, text, retries=retries, timeout=timeout)
        if emb is None:
            return pos, k_id, None, "empty text or embedding returned None"
        return pos, k_id, emb, None
    except Exception as e:
        return pos, k_id, None, str(e)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_path", type=str, default=str(IN_PATH))
    ap.add_argument("--out_path", type=str, default=str(OUT_PATH))
    ap.add_argument("--ollama_url", type=str, default="http://localhost:11434")
    ap.add_argument("--emb_model", type=str, default=DEFAULT_EMB_MODEL)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--retries", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--keep_failed", action="store_true", help="Keep items that fail embedding with embedding=[]")
    args = ap.parse_args()

    rows = load_json(Path(args.in_path))
    if not isinstance(rows, list):
        raise ValueError("knowledge.json must be a JSON list")

    tasks: List[Tuple[int, str, str]] = []
    for pos, r in enumerate(rows):
        if not isinstance(r, dict):
            continue
        k_id = r.get("k_id")
        text = r.get("text")
        if isinstance(k_id, str) and isinstance(text, str) and text.strip():
            tasks.append((pos, k_id, text.strip()))

    print(f"[INFO] valid knowledge items: {len(tasks)}", file=sys.stderr)
    print(f"[INFO] ollama_url={args.ollama_url} emb_model={args.emb_model} workers={args.workers}", file=sys.stderr)

    results_by_pos: Dict[int, Dict[str, Any]] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = [
            ex.submit(
                _worker,
                pos,
                k_id,
                text,
                args.ollama_url,
                args.emb_model,
                args.retries,
                args.timeout,
            )
            for pos, k_id, text in tasks
        ]
        for fut in as_completed(futs):
            pos, k_id, emb, err = fut.result()
            done += 1
            if err or emb is None:
                if args.keep_failed:
                    results_by_pos[pos] = {"k_id": k_id, "embedding": []}
                    print(f"[KEEP-EMPTY] {done}/{len(tasks)} {k_id}: {err}", file=sys.stderr)
                else:
                    print(f"[SKIP] {done}/{len(tasks)} {k_id}: {err}", file=sys.stderr)
                continue

            results_by_pos[pos] = {"k_id": k_id, "embedding": emb}
            print(f"[OK] {done}/{len(tasks)} {k_id} (dim={len(emb)})", file=sys.stderr)

    out_list: List[Dict[str, Any]] = []
    for pos, k_id, _text in tasks:
        if pos in results_by_pos:
            out_list.append(results_by_pos[pos])

    save_json(Path(args.out_path), out_list)
    print(f"[DONE] wrote {args.out_path} ({len(out_list)} items)", file=sys.stderr)


if __name__ == "__main__":
    main()

