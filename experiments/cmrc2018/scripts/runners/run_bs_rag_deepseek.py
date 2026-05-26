from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.answering_core import run_answering
from core.experiment_paths import BS_RAG_PROCURED_DIR, BS_RAG_RESULTS_DEEPSEEK_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    if not api_key:
        raise RuntimeError('Set DEEPSEEK_API_KEY')

    run_answering(
        procured_root=BS_RAG_PROCURED_DIR,
        results_root=BS_RAG_RESULTS_DEEPSEEK_DIR,
        model='deepseek-chat',
        api_key=api_key,
        base_url='https://api.deepseek.com',
        suffix='',
        workers=args.workers,
    )


if __name__ == '__main__':
    main()
