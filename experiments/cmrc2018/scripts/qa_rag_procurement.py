from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "runners/qa_rag_procurement.py"), run_name="__main__")

