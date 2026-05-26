from __future__ import annotations

import argparse

from core.judge_core import run_judge
from core.experiment_paths import DATASET_DIR


def _main(results_dir: str, eval_dir: str) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    run_judge(
        results_root=DATASET_DIR / results_dir,
        eval_root=DATASET_DIR / eval_dir,
        workers=args.workers,
    )
