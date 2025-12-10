"""
Simple Streamlit front end to pick an audio file, run the anti-spoof model, and show results.

Run:
  streamlit run app_streamlit.py --server.headless true
"""

import tempfile
import time
from pathlib import Path

import librosa
import streamlit as st
import torch

from inference_single import build_args, load_model
from data_utils_SSL import process_Rawboost_feature, pad


DEFAULT_CHECKPOINTS = [
    "logs/model_weighted_CCE_1_1_aasist_ASV19_wavlm_large_20251130-170641/last.pth",
    "logs/model_weighted_CCE_1_4_aasist_ASV19_wavlm_large_20251208-023535/last.pth",  # smoke run
]


@st.cache_resource
def load_cached_model(checkpoint: str, ssl_model: str, algo: int, device_str: str):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    args_ns = build_args(ssl_model, algo)
    model = load_model("aasist", args_ns, device, checkpoint)
    return model, args_ns, device


def run_inference(model, args_ns, device, audio_path: Path, cut: int):
    start = time.time()
    wav, _ = librosa.load(str(audio_path), sr=16000)
    wav = process_Rawboost_feature(wav, 16000, args_ns, args_ns.algo)
    wav = pad(wav, cut)
    x = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu()
    elapsed = time.time() - start
    score_bona = float(probs[1])
    score_spoof = float(probs[0])
    pred = "bonafide" if score_bona >= score_spoof else "spoof"
    return pred, score_bona, score_spoof, elapsed


def main():
    st.set_page_config(page_title="Audio Anti-Spoof Demo", layout="wide")

    # Dark dashboard styling inspired by the provided mock
    st.markdown(
        """
        <style>
        body, .block-container {
            background: #0c1a2a;
            color: #e8f0ff;
        }
        .stTextInput > div > div > input,
        .stNumberInput input {
            background: #0f2135;
            color: #e8f0ff;
            border-radius: 8px;
        }
        .metric-card {
            background: #0f2135;
            border: 1px solid #1f3b57;
            border-radius: 14px;
            padding: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.35);
        }
        .metric-title { font-size: 13px; letter-spacing: 1px; color: #9cb6d1; text-transform: uppercase; }
        .metric-value { font-size: 32px; font-weight: 700; margin-top: 6px; }
        .metric-sub { font-size: 12px; color: #7fa3c4; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Evaluation Metrics")
    st.markdown("## Model Performance")

    # checkpoint selection
    existing_ckpt = next((p for p in DEFAULT_CHECKPOINTS if Path(p).is_file()), "")
    ckpt_path = st.text_input("Checkpoint path", value=existing_ckpt)
    ssl_model = st.selectbox("SSL upstream", ["wavlm_large"], index=0)
    algo = st.number_input("RawBoost algo id", min_value=0, max_value=10, value=5, step=1)
    cut = st.number_input("Padding length (samples)", min_value=8000, max_value=192000, value=192000, step=8000)
    device_choice = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_str = st.text_input("Device", value=device_choice)

    uploaded = st.file_uploader("Upload audio (.wav/.flac)", type=["wav", "flac"])

    if st.button("Run analysis", type="primary") and uploaded:
        if not ckpt_path or not Path(ckpt_path).is_file():
            st.error("Checkpoint not found. Please provide a valid path.")
            return

        with st.spinner("Loading model..."):
            model, args_ns, device = load_cached_model(ckpt_path, ssl_model, int(algo), device_str)
            args_ns.algo = int(algo)  # ensure algo stored on args

        suffix = Path(uploaded.name).suffix or ".wav"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.getbuffer())
            tmp_path = Path(tmp.name)

        with st.spinner("Running inference..."):
            pred, score_bona, score_spoof, elapsed = run_inference(model, args_ns, device, tmp_path, int(cut))

        tmp_path.unlink(missing_ok=True)

        # Metrics grid
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Prediction</div>
                    <div class="metric-value" style="color:{'#00e676' if pred=='bonafide' else '#ff6b6b'};">{pred.upper()}</div>
                    <div class="metric-sub">Higher bonafide is better</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Bonafide Probability</div>
                    <div class="metric-value">{score_bona*100:.2f}%</div>
                    <div class="metric-sub">Target: maximize</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-title">Spoof Probability</div>
                    <div class="metric-value">{score_spoof*100:.2f}%</div>
                    <div class="metric-sub">Target: minimize</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        c4, c5 = st.columns(2)
        with c4:
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 2px solid #ff6b6b;">
                    <div class="metric-title">Equal Error Rate (EER)</div>
                    <div class="metric-value" style="color:#ff6b6b;">–</div>
                    <div class="metric-sub">Lower is better (not computed in single-file inference)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c5:
            st.markdown(
                f"""
                <div class="metric-card" style="border-top: 2px solid #00c896;">
                    <div class="metric-title">Processing Time</div>
                    <div class="metric-value">{elapsed:.2f}s</div>
                    <div class="metric-sub">Per file (includes I/O & preprocessing)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.caption("Model: AASIST backend with wavlm_large frontend. Requires checkpoint path to be valid.")


if __name__ == "__main__":
    main()
