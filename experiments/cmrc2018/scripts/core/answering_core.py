from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from openai import OpenAI

from core.experiment_paths import canonical_setting_name
from core.shared_rag import ANSWER_SYSTEM_PROMPT, build_answer_user_prompt, coerce_answer_json, load_json, save_json, strip_code_fences


def _score(pred: str, gold: str) -> int:
    return int((pred or "").strip().upper() == (gold or "").strip().upper() and bool(gold))


def _call_answer(
    client: OpenAI,
    model: str,
    question: str,
    options: dict[str, Any],
    winners: list[Any],
    retries: int = 4,
    temperature: float | None = None,
) -> dict[str, str] | None:
    prompt = build_answer_user_prompt(question, options, winners)
    last = ""
    for i in range(retries):
        try:
            req = {
                "model": model,
                "messages": [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                "timeout": 180,
            }
            if temperature is not None:
                req["temperature"] = temperature

            resp = client.chat.completions.create(
                **req,
            )
            raw = strip_code_fences(resp.choices[0].message.content or "")
            last = raw[:400]
            parsed = coerce_answer_json(json.loads(raw))
            if parsed:
                return parsed
        except Exception:
            time.sleep(min(2 ** (i + 1), 8))
    return None


def run_answering(procured_root: Path, results_root: Path, model: str, api_key: str, base_url: str | None, suffix: str = "", workers: int = 8) -> None:
    client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)
    temperature = 0.0 if base_url else None
    results_root.mkdir(parents=True, exist_ok=True)

    setting_dirs = [d for d in sorted(procured_root.iterdir()) if d.is_dir()]
    for in_dir in setting_dirs:
        setting_name = canonical_setting_name(in_dir.name)
        out_dir = results_root / (f"{setting_name}_{suffix}" if suffix else setting_name)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(in_dir.glob("query_*.json"))

        def worker(path: Path) -> None:
            obj = load_json(path)
            question = str(obj.get("question", ""))
            options = obj.get("options", {}) if isinstance(obj.get("options"), dict) else {}
            winners = obj.get("winners", []) if isinstance(obj.get("winners"), list) else []
            llm = _call_answer(client, model, question, options, winners, temperature=temperature) or {"Answer": "A", "Explanation": "Failed; fallback."}
            obj["llm_output"] = llm
            obj["score"] = _score(llm.get("Answer", ""), str(obj.get("gold_answer", "")))
            save_json(out_dir / path.name, obj)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(worker, p) for p in files]
            for fut in as_completed(futs):
                fut.result()
