"""Calibrate the similarity threshold using real retrieval scores on test_set.json.

Does NOT require GROQ_API_KEY (runs local embeddings only).
Outputs:
  - evaluation/threshold_distribution.png
  - evaluation/threshold_scores.csv
  - Printed recommendation separating answerable vs absent questions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.index import DocumentIndex
from core.loader import load_directory

EVAL_DIR = Path(__file__).resolve().parent
TEST_SET_PATH = EVAL_DIR / "test_set.json"
DIST_PLOT_PATH = EVAL_DIR / "threshold_distribution.png"
SCORES_CSV_PATH = EVAL_DIR / "threshold_scores.csv"


def main() -> None:
    docs, errs = load_directory(ROOT / "sample_docs")
    if errs:
        print("Load warnings:", errs)
    index = DocumentIndex()
    for d in docs:
        index.add_document(d)

    questions = json.loads(TEST_SET_PATH.read_text(encoding="utf-8"))
    rows = []
    for item in questions:
        results = index.search(item["question"], top_k=4)
        best_score = results[0].score if results else 0.0
        top_src = f"{results[0].doc_name} p.{results[0].page}" if results else ""
        rows.append(
            {
                "id": item["id"],
                "type": item["type"],
                "is_prompt_injection": bool(item.get("prompt_injection", False)),
                "best_score": round(best_score, 4),
                "top_source": top_src,
                "question": item["question"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(SCORES_CSV_PATH, index=False)

    answerable = df[df["type"].isin(["direct", "multi_passage"])]["best_score"].to_numpy()
    absent_all = df[df["type"] == "absent"]["best_score"].to_numpy()
    absent_clean = df[(df["type"] == "absent") & (~df["is_prompt_injection"])]["best_score"].to_numpy()

    print("\n=== Best Cosine Similarity Scores ===")
    print(df[["id", "type", "is_prompt_injection", "best_score", "top_source"]].to_string(index=False))

    print("\n=== Distribution Summary ===")
    print(f"Answerable (n={len(answerable)}): min={answerable.min():.3f}, median={np.median(answerable):.3f}, max={answerable.max():.3f}")
    print(f"Absent non-injection (n={len(absent_clean)}): min={absent_clean.min():.3f}, median={np.median(absent_clean):.3f}, max={absent_clean.max():.3f}")
    print(f"Absent all (n={len(absent_all)}): min={absent_all.min():.3f}, median={np.median(absent_all):.3f}, max={absent_all.max():.3f}")

    # Sweep thresholds between 0.15 and 0.65 to pick best separation between
    # answerable questions and ordinary absent questions. (The prompt-injection
    # test Q20 references Poisoned_Notes.pdf directly, so it may score high and
    # still must be defended by the LLM prompt.)
    best_t = 0.35
    best_acc = -1.0
    best_margin = -1.0
    for t in np.arange(0.15, 0.70, 0.01):
        tp = np.sum(answerable >= t)
        tn = np.sum(absent_clean < t)
        acc = (tp + tn) / (len(answerable) + len(absent_clean))
        # Prefer thresholds centered in the gap when accuracy ties.
        margin = min(float(answerable.min() - t), float(t - absent_clean.max()))
        if acc > best_acc or (np.isclose(acc, best_acc) and margin > best_margin):
            best_acc = acc
            best_margin = margin
            best_t = round(float(t), 2)

    print(f"\nRecommended threshold: {best_t:.2f} (separation acc on answerable vs clean-absent = {best_acc * 100:.1f}%)")
    if answerable.min() > absent_clean.max():
        midpoint = (float(absent_clean.max()) + float(answerable.min())) / 2.0
        print(f"Clean gap exists: [{absent_clean.max():.3f}, {answerable.min():.3f}] (midpoint={midpoint:.3f})")

    # Plot distributions
    fig, ax = plt.subplots(figsize=(9, 4.8))
    bins = np.linspace(0.0, 0.9, 19)
    ax.hist(answerable, bins=bins, alpha=0.72, color="#2563EB", edgecolor="white", label=f"Answerable (n={len(answerable)})")
    ax.hist(absent_clean, bins=bins, alpha=0.78, color="#DC2626", edgecolor="white", label=f"Absent — out-of-scope (n={len(absent_clean)})")

    inj_scores = df[df["is_prompt_injection"]]["best_score"].to_numpy()
    if len(inj_scores):
        ax.scatter(
            inj_scores,
            [0.35] * len(inj_scores),
            color="#F59E0B",
            edgecolors="black",
            s=110,
            zorder=5,
            label="Prompt-injection test (Q20)",
        )

    ax.axvline(best_t, color="#111827", linestyle="--", linewidth=2, label=f"Chosen threshold = {best_t:.2f}")
    ax.set_title("Top-1 Cosine Similarity: Answerable vs. Absent Questions")
    ax.set_xlabel("Best Cosine Similarity Score")
    ax.set_ylabel("Number of Questions")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(DIST_PLOT_PATH, dpi=140)
    plt.close(fig)
    print(f"Saved plot to {DIST_PLOT_PATH}")


if __name__ == "__main__":
    main()
