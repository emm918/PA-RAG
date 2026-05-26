from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from google import genai

from core.experiment_paths import canonical_setting_name
from core.shared_rag import build_judge_prompt, coerce_judge_json, load_json, save_json


def _call_judge(client: Any, model: str, prompt: str, retries: int = 4) -> dict[str, Any] | None:
    for i in range(retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config={"response_mime_type": "application/json", "temperature": 0.0},
            )
            obj = json.loads((getattr(resp, "text", "") or "").strip())
            parsed = coerce_judge_json(obj)
            if parsed:
                return parsed
        except Exception:
            time.sleep(min(2 ** (i + 1), 8))
    return None


def run_judge(results_root: Path, eval_root: Path, model: str = "gemini-2.5-flash", workers: int = 8) -> None:
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1").strip()
    if not project:
        raise RuntimeError("Set GOOGLE_CLOUD_PROJECT")
    client = genai.Client(vertexai=True, project=project, location=location)
    eval_root.mkdir(parents=True, exist_ok=True)

    setting_dirs = [d for d in sorted(results_root.iterdir()) if d.is_dir()]
    for in_dir in setting_dirs:
        out_dir = eval_root / canonical_setting_name(in_dir.name)
        out_dir.mkdir(parents=True, exist_ok=True)
        files = sorted(in_dir.glob("query_*.json"))

        def worker(path: Path) -> None:
            obj = load_json(path)
            llm_out = obj.get("llm_output", {}) if isinstance(obj.get("llm_output"), dict) else {}
            prompt = build_judge_prompt(
                question=str(obj.get("question", "")),
                options=obj.get("options", {}) if isinstance(obj.get("options"), dict) else {},
                winners=obj.get("winners", []) if isinstance(obj.get("winners"), list) else [],
                pred_answer=str(llm_out.get("Answer", "")),
                pred_expl=str(llm_out.get("Explanation", "")),
            )
            judge_output = _call_judge(client, model, prompt) or {
                "evidence_support": {"score": 0},
                "justification_strength": {"score": 0},
                "logical_consistency": {"score": 0},
            }
            obj["judge_output"] = judge_output
            save_json(out_dir / path.name, obj)

        with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
            futs = [ex.submit(worker, p) for p in files]
            for fut in as_completed(futs):
                fut.result()
