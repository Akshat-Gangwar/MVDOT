"""Markdown tables for the final ablation (scripts/run_final_ablation.sh).

Each run contributes the mean of its last 10 epochs; tables show mean ± std over
seeds. Runs with fewer than 100 epochs are ignored. Usage, from the repo root:

    python scripts/summarize_final_ablation.py
"""
import csv
import glob
import re
import statistics
from pathlib import Path

ROOT = Path("experiments/diagnostics/final_20261104")
PAPER = {
    "cub": {"1.0": (87.33, 79.87, 74.89), "0.5": (77.67, 73.08, 62.35), "0.0": (67.00, 62.51, 49.14)},
    "caltech5v": {"1.0": (89.36, 83.27, 80.29), "0.5": (89.21, 79.80, 78.60), "0.0": (86.57, 76.49, 74.14)},
}
CONFIGS = ("base", "restarts", "full")
METRICS = ("acc", "nmi", "ari")


def summarize(dataset, config, rate):
    seeds, values = [], {metric: [] for metric in METRICS}
    for path in sorted(glob.glob(str(ROOT / dataset / f"metrics_{config}_s*_rate{rate}.csv"))):
        with open(path, newline="") as file:
            rows = list(csv.DictReader(file))
        if len(rows) < 100:
            continue
        seeds.append(re.search(r"_s(\d+)_", path).group(1))
        for metric in METRICS:
            values[metric].append(100 * sum(float(row[metric]) for row in rows[-10:]) / 10)
    return seeds, values


def fmt(values):
    spread = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.1f} ± {spread:.1f}"


def main():
    for dataset in PAPER:
        print(f"\n### {dataset}\n")
        print("| Rate | Config | Seeds | ACC | NMI | ARI |")
        print("|---|---|---|---|---|---|")
        for rate, paper in PAPER[dataset].items():
            print(f"| {rate} | paper | - | {paper[0]:.2f} | {paper[1]:.2f} | {paper[2]:.2f} |")
            for config in CONFIGS:
                seeds, values = summarize(dataset, config, rate)
                if seeds:
                    cells = " | ".join(fmt(values[metric]) for metric in METRICS)
                    print(f"| {rate} | {config} | {','.join(seeds)} | {cells} |")


if __name__ == "__main__":
    main()
