"""Plot Track 1 results from an outputs/archive-style run (batch_01..batch_NN)."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def load_batches(out_dir: Path):
    batches = []
    for batch_dir in sorted(out_dir.glob("batch_*")):
        summary = json.loads((batch_dir / "track1_summary.json").read_text())
        batches.append({"name": batch_dir.name, **summary})
    return batches


def load_strategy_stats(out_dir: Path):
    stats = defaultdict(lambda: {"valid": 0, "invalid": 0, "scores": []})
    for batch_dir in sorted(out_dir.glob("batch_*")):
        candidates = json.loads((batch_dir / "track1_candidates.json").read_text())
        for c in candidates:
            s = stats[c["strategy"]]
            if c["valid"]:
                s["valid"] += 1
                s["scores"].append(c["score"])
            else:
                s["invalid"] += 1
    rows = []
    for strategy, s in stats.items():
        n = s["valid"] + s["invalid"]
        rows.append({
            "strategy": strategy,
            "valid": s["valid"],
            "invalid": s["invalid"],
            "valid_rate": s["valid"] / n if n else 0.0,
            "avg_score": sum(s["scores"]) / len(s["scores"]) if s["scores"] else 0.0,
        })
    rows.sort(key=lambda r: -r["avg_score"])
    return rows


def plot_batches(batches, out_path: Path):
    names = [b["name"].replace("batch_", "B") for b in batches]
    valid = [b["valid_candidates"] for b in batches]
    invalid = [b["invalid_candidates"] for b in batches]
    pairs = [b["num_preference_pairs"] for b in batches]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.bar(names, valid, label="valid", color="#4c72b0")
    ax1.bar(names, invalid, bottom=valid, label="invalid", color="#dd8452")
    ax1.set_title("Rewrite candidates per batch (valid vs invalid)")
    ax1.set_ylabel("candidates")
    ax1.legend()
    ax1.tick_params(axis="x", rotation=45)

    ax2.bar(names, pairs, color="#55a868")
    ax2.set_title("Preference pairs per batch")
    ax2.set_ylabel("pairs")
    ax2.set_ylim(0, 10)
    ax2.tick_params(axis="x", rotation=45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_strategies(rows, out_path: Path):
    names = [r["strategy"] for r in rows]
    rates = [r["valid_rate"] * 100 for r in rows]
    scores = [r["avg_score"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.barh(names, rates, color="#4c72b0")
    ax1.set_xlabel("valid rate (%)")
    ax1.set_title("Rewrite validity rate by strategy")
    ax1.invert_yaxis()

    ax2.barh(names, scores, color="#c44e52")
    ax2.set_xlabel("avg reranker score")
    ax2.set_title("Average score by strategy")
    ax2.invert_yaxis()

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot Track 1 archive run results")
    parser.add_argument("--out", default="outputs/archive", help="run output directory with batch_NN subdirs")
    parser.add_argument("--plots-dir", default=None, help="where to save PNGs (default: <out>/plots)")
    args = parser.parse_args()

    out_dir = Path(args.out)
    plots_dir = Path(args.plots_dir) if args.plots_dir else out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    batches = load_batches(out_dir)
    strategy_rows = load_strategy_stats(out_dir)

    plot_batches(batches, plots_dir / "batches.png")
    plot_strategies(strategy_rows, plots_dir / "strategies.png")

    total_docs = sum(b["num_articles"] for b in batches)
    total_pairs = sum(b["num_preference_pairs"] for b in batches)
    total_valid = sum(b["valid_candidates"] for b in batches)
    total_invalid = sum(b["invalid_candidates"] for b in batches)
    print(f"{len(batches)} batches, {total_docs} articles, {total_pairs} preference pairs")
    print(f"valid candidates: {total_valid}, invalid: {total_invalid} "
          f"({total_valid / (total_valid + total_invalid):.1%} valid)")
    print(f"saved: {plots_dir / 'batches.png'}")
    print(f"saved: {plots_dir / 'strategies.png'}")


if __name__ == "__main__":
    main()
