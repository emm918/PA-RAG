from __future__ import annotations

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).resolve().parent / 'pipeline/stage5_embed_knowledge.py'), run_name='__main__')
