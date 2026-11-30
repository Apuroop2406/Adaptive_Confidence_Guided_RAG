"""Concise research-only entry point for Baseline vs Adaptive vs ACG-RAG."""

import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from experiments.run_ablation import run_all_experiments
from src.evaluation import load_experiment_results


RESULTS_DIR = PROJECT_ROOT / "results"


def _write_combined_results() -> None:
    paths = [
        RESULTS_DIR / "baseline_results.csv",
        RESULTS_DIR / "adaptive_results.csv",
        RESULTS_DIR / "confidence_results.csv",
    ]
    rows = []
    for path in paths:
        rows.extend(load_experiment_results(path))
    if not rows:
        return
    fields = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with (RESULTS_DIR / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    result = run_all_experiments(verbose=True)
    _write_combined_results()
    (RESULTS_DIR / "summary.json").write_text(
        json.dumps(result["metrics"], indent=2, ensure_ascii=True),
        encoding="utf-8",
    )
    print("=" * 60)
    print("                 ACG-RAG EXPERIMENT")
    print("=" * 60)
    print("Results saved to:")
    print("results/results.csv")
    print("results/summary.json")
    print("results/plots/")
