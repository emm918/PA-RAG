from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / "pipeline/stage6_make_holder_mapping.py"), run_name="__main__")

