from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "runners/judge_qa_rag_deepseek_with_gemini.py"), run_name="__main__")

