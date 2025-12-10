"""
Generate presentation-ready plots for ASVspoof CM score files.

Input file format (same as dev_score.txt):
    <utt_id> <...optional fields...> <label> <score>
where label is "bonafide" or "spoof" and score is a float.

Outputs (png) are written to the specified output directory:
  - <stem>_roc.png : ROC curve with AUC/EER annotated
  - <stem>_hist.png: Score distribution by label
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics


def load_scores(path: Path):
    labels, scores = [], []
    with path.open() as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            label = parts[-2].lower()
            score = float(parts[-1])
            if label not in {"bonafide", "spoof"}:
                raise ValueError(f"Unrecognized label '{label}' in line: {line.strip()}")
            labels.append(1 if label == "bonafide" else 0)
            scores.append(score)
    if not scores:
        raise ValueError(f"No scores found in {path}")
    return np.array(labels), np.array(scores, dtype=np.float32)


def compute_eer(y_true, y_score):
    fpr, tpr, _ = metrics.roc_curve(y_true, y_score)
    fnr = 1 - tpr
    eer_idx = np.nanargmin(np.abs(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return eer, fpr, tpr


def plot_roc(fpr, tpr, auc, eer, out_path: Path, title: str):
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"ROC (AUC={auc:.2f}%)", color="#1f77b4")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    # mark EER point (FPR=FNR)
    plt.plot([eer], [1 - eer], "ro", label=f"EER={eer*100:.2f}%")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_hist(scores, labels, out_path: Path, title: str):
    plt.figure(figsize=(6, 4))
    bona = scores[labels == 1]
    spoof = scores[labels == 0]
    bins = 30
    plt.hist(spoof, bins=bins, alpha=0.7, label="spoof", color="#d62728")
    plt.hist(bona, bins=bins, alpha=0.7, label="bonafide", color="#2ca02c")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Plot ROC and score histograms from ASVspoof scores.")
    parser.add_argument("score_file", type=Path, help="Path to dev_score.txt (or similar).")
    parser.add_argument("--out_dir", type=Path, default=Path("presentation_outputs"), help="Directory to save plots.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    y_true, y_score = load_scores(args.score_file)

    auc = metrics.roc_auc_score(y_true, y_score) * 100.0
    eer, fpr, tpr = compute_eer(y_true, y_score)
    # Use two-level parent to disambiguate files with same stem under different runs
    title_base = f"{args.score_file.parent.parent.name}_{args.score_file.parent.name}_{args.score_file.stem}"

    roc_path = args.out_dir / f"{title_base}_roc.png"
    hist_path = args.out_dir / f"{title_base}_hist.png"

    plot_roc(fpr, tpr, auc, eer, roc_path, f"{title_base} ROC")
    plot_hist(y_score, y_true, hist_path, f"{title_base} Score Distribution")

    acc = ((y_score > 0).astype(int) == y_true).mean() * 100.0
    print(f"{args.score_file}: N={len(y_true)}, Acc@0={acc:.2f}%, AUC={auc:.2f}%, EER={eer*100:.2f}%")
    print(f"Saved: {roc_path}")
    print(f"Saved: {hist_path}")


if __name__ == "__main__":
    main()
