"""
Lightweight single-file inference for a trained checkpoint.

Usage:
  python inference_single.py --audio_path path/to/file.flac --checkpoint logs/<run_tag>/last.pth --ssl_model wavlm_large

Notes:
  - Expects the same RawBoost preprocessing defaults as training.
  - Downloads the SSL upstream via s3prl on first run (requires network).
"""

import argparse
import os
import torch
import librosa
from types import SimpleNamespace

from aasist_model import Model as aasist_model
# from sls_model import Model as sls_model  # Uncomment if you add support below
from data_utils_SSL import process_Rawboost_feature, pad


def build_args(ssl_model: str, algo: int) -> SimpleNamespace:
    # Defaults copied from main2.py parser
    return SimpleNamespace(
        ssl_model=ssl_model,
        algo=algo,
        nBands=5,
        minF=20,
        maxF=8000,
        minBW=100,
        maxBW=1000,
        minCoeff=10,
        maxCoeff=100,
        minG=0,
        maxG=0,
        minBiasLinNonLin=5,
        maxBiasLinNonLin=20,
        N_f=5,
        P=10,
        g_sd=2,
        SNRmin=10,
        SNRmax=40,
        emb_size=256,     # for XLSR Mamba if ever used
        num_encoders=12   # for XLSR Mamba if ever used
    )


def load_model(model_arch: str, args_ns: SimpleNamespace, device: torch.device, checkpoint: str):
    if model_arch == "aasist":
        model = aasist_model(args_ns, device)
    else:
        raise ValueError(f"Unsupported model_arch '{model_arch}' in this script (supported: aasist)")

    state = torch.load(checkpoint, map_location=device)
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def infer(audio_path: str, checkpoint: str, model_arch: str, ssl_model: str, algo: int, device: str, cut: int):
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    args_ns = build_args(ssl_model, algo)
    model = load_model(model_arch, args_ns, device, checkpoint)

    # Load and preprocess audio
    wav, _ = librosa.load(audio_path, sr=16000)
    wav = process_Rawboost_feature(wav, 16000, args_ns, algo)
    wav = pad(wav, cut)
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(device)  # shape (1, T)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0)

    score_bona = float(probs[1].cpu())
    score_spoof = float(probs[0].cpu())
    pred = "bonafide" if score_bona >= score_spoof else "spoof"

    print(f"Checkpoint: {checkpoint}")
    print(f"Audio:      {audio_path}")
    print(f"Device:     {device}")
    print("\n" + "=" * 60)
    print(f" PREDICTION: {pred.upper()} ")
    print(f"   bona fide prob: {score_bona:.4f}")
    print(f"   spoof prob    : {score_spoof:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run single-file inference with a trained checkpoint.")
    parser.add_argument("--audio_path", required=True, help="Path to .flac/.wav file to score")
    parser.add_argument("--checkpoint", required=True, help="Path to trained model checkpoint (e.g., logs/<run>/last.pth)")
    parser.add_argument("--model_arch", default="aasist", choices=["aasist"], help="Backend model architecture")
    parser.add_argument("--ssl_model", default="wavlm_large", help="Upstream SSL model name (same as training)")
    parser.add_argument("--algo", type=int, default=5, help="RawBoost augmentation id (match training)")
    parser.add_argument("--device", default="cuda:0", help="Device string (uses CPU if CUDA unavailable)")
    parser.add_argument("--cut", type=int, default=192000, help="Padding length; match training cut length")
    args = parser.parse_args()

    if not os.path.isfile(args.audio_path):
        raise FileNotFoundError(f"Audio file not found: {args.audio_path}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    infer(
        audio_path=args.audio_path,
        checkpoint=args.checkpoint,
        model_arch=args.model_arch,
        ssl_model=args.ssl_model,
        algo=args.algo,
        device=args.device,
        cut=args.cut,
    )
