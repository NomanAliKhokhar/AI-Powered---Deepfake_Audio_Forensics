"""
Generate a UMAP projection of embeddings from the trained AASIST checkpoint.

Expected file list format (one entry per line):
    /abs/path/to/audio.wav 1
    /abs/path/to/other.flac 0
Blank lines and lines starting with '#' are ignored. Labels are kept as
strings so you can pass integers or class names.

Usage:
  python umap_embed.py \
    --filelist data/files_and_labels.txt \
    --checkpoint logs/model_weighted_CCE_1_1_aasist_ASV19_wavlm_large_20251130-170641/last.pth \
    --ssl_model wavlm_large \
    --algo 5 \
    --cut 192000 \
    --save_path umap.png
"""

import argparse
import os
from typing import List, Tuple

import librosa
import matplotlib.pyplot as plt
import numpy as np
import torch
import umap

from aasist_model import Model as AASISTModel
from data_utils_SSL import process_Rawboost_feature, pad
from inference_single import build_args


def parse_filelist(path: str) -> List[Tuple[str, str]]:
    entries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(f"Filelist line must contain path and label: '{line}'")
            audio_path, label = parts[0], parts[1]
            entries.append((audio_path, label))
    if not entries:
        raise ValueError("Filelist is empty after parsing.")
    return entries


def load_model(checkpoint: str, ssl_model: str, algo: int, device: torch.device):
    args = build_args(ssl_model, algo)
    model = AASISTModel(args, device)
    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model, args


def extract_embeddings(
    model: torch.nn.Module,
    args,
    entries: List[Tuple[str, str]],
    cut: int,
    device: torch.device,
):
    embeddings = []
    labels = []

    def hook_fn(module, inp, _out):
        # inp[0] is the last hidden vector before classification
        embeddings.append(inp[0].detach().cpu())

    hook = model.out_layer.register_forward_hook(hook_fn)

    with torch.no_grad():
        for audio_path, label in entries:
            if not os.path.isfile(audio_path):
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

            wav, _ = librosa.load(audio_path, sr=16000)
            wav = process_Rawboost_feature(wav, 16000, args, args.algo)
            wav = pad(wav, cut)
            x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(device)
            _ = model(x)
            labels.append(label)

    hook.remove()

    all_emb = torch.cat(embeddings, dim=0)  # (N, 160)
    return all_emb, labels


def run_umap(embeddings: torch.Tensor):
    n = embeddings.shape[0]
    # For very small datasets, fall back to PCA/identity to avoid UMAP graph issues.
    if n < 3:
        arr = embeddings.cpu().numpy()
        if arr.shape[1] > 2:
            from sklearn.decomposition import PCA
            arr = PCA(n_components=2).fit_transform(arr)
        elif arr.shape[1] == 1:
            arr = np.stack([arr[:, 0], np.zeros_like(arr[:, 0])], axis=1)
        return arr

    reducer = umap.UMAP(
        n_neighbors=max(2, min(15, n - 1)),
        min_dist=0.1,
        metric="cosine",
        random_state=0,
    )
    try:
        return reducer.fit_transform(embeddings.numpy())
    except ValueError:
        # Graph may be empty; fall back to PCA.
        from sklearn.decomposition import PCA
        return PCA(n_components=2).fit_transform(embeddings.numpy())


def plot_umap(proj, labels, save_path: str):
    plt.figure(figsize=(8, 6))
    # Map labels to colors
    unique = sorted(set(labels))
    label_to_idx = {lab: i for i, lab in enumerate(unique)}
    colors = [label_to_idx[l] for l in labels]
    sc = plt.scatter(proj[:, 0], proj[:, 1], c=colors, cmap="tab10", s=18, alpha=0.85)
    handles = sc.legend_elements()[0]
    plt.legend(handles, unique, title="Label", loc="best")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.title("AASIST Embedding UMAP")
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    print(f"Saved UMAP to {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Generate UMAP for AASIST embeddings.")
    parser.add_argument("--filelist", required=True, help="Text file with 'path label' per line.")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to trained checkpoint (e.g., logs/.../last.pth)",
    )
    parser.add_argument("--ssl_model", default="wavlm_large", help="SSL model name used in training.")
    parser.add_argument("--algo", type=int, default=5, help="RawBoost augmentation id used in training.")
    parser.add_argument("--cut", type=int, default=192000, help="Padding length used in training.")
    parser.add_argument("--device", default="cuda:0", help="Device string; falls back to CPU if CUDA unavailable.")
    parser.add_argument("--save_path", default="umap.png", help="Where to save the plot.")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    entries = parse_filelist(args.filelist)

    model, model_args = load_model(args.checkpoint, args.ssl_model, args.algo, device)
    model_args.algo = args.algo  # ensure algo is accessible in processing

    emb, labels = extract_embeddings(model, model_args, entries, args.cut, device)
    proj = run_umap(emb)
    plot_umap(proj, labels, args.save_path)


if __name__ == "__main__":
    main()
