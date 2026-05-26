from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "runners/run_qa_rag_gpt.py"), run_name="__main__")

