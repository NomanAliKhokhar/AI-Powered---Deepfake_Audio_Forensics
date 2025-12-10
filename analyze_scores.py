"""
Quick metrics for ASVspoof CM score files.

Input file format (typical ASVspoof dev_score.txt):
    <utt_id> <...optional fields...> <label> <score>
where label is "bonafide" or "spoof" and score is a float.
The script is agnostic to extra columns in the middle.
"""

import argparse
from pathlib import Path

import numpy as np
from sklearn import metrics


def load_scores(path: Path):
    labels = []
    scores = []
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
    eer_idx = np.nanargmin(np.absolute(fnr - fpr))
    eer = (fpr[eer_idx] + fnr[eer_idx]) / 2
    return eer * 100.0


def main():
    parser = argparse.ArgumentParser(description="Compute basic metrics from ASVspoof score file.")
    parser.add_argument("score_file", type=Path, help="Path to dev_score.txt (or similar).")
    parser.add_argument("--threshold", type=float, default=0.0, help="Threshold for accuracy (bonafide if score>thr).")
    args = parser.parse_args()

    y_true, y_score = load_scores(args.score_file)

    y_pred = (y_score > args.threshold).astype(int)
    acc = (y_pred == y_true).mean() * 100.0
    eer = compute_eer(y_true, y_score)
    auc = metrics.roc_auc_score(y_true, y_score) * 100.0

    print(f"File     : {args.score_file}")
    print(f"N        : {len(y_true)}")
    print(f"Acc @ {args.threshold:+.3f}: {acc:.2f}%")
    print(f"AUC      : {auc:.2f}%")
    print(f"EER      : {eer:.2f}%")


if __name__ == "__main__":
    main()
