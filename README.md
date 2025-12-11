# SSL Anti-Spoofing (SSL frontends + AASIST/SLS backends)

This repo trains and serves an audio anti-spoofing model using self-supervised frontends (e.g., WavLM) and downstream classifiers (AASIST, SLS, XLSR-Mamba). It contains training, evaluation, single-file inference, and a Streamlit demo.

## What's in here
- `main2.py` - training/eval entrypoint (config-driven).
- `inference_single.py` - score a single `.wav/.flac` with a trained checkpoint.
- `app_streamlit.py` - lightweight UI for ad-hoc scoring.
- `config.py` - reads experiment settings from `sample.env` (or your own `.env`).
- `example_configs/*.env.example` - templates for common datasets (ASV19, MLAAD).
- `requirements_clean.txt` - pinned dependencies; `environment.yaml` for a conda base.

## Prerequisites
- Python 3.10 (matches `environment.yaml`).
- CUDA-capable GPU recommended (training uses PyTorch 2.2).
- Audio stack: `sox` binary and `ffmpeg` should be available if you run your own audio conversions.

## Setup
1) Create an environment (pick one):
```bash
# Conda (recommended)
conda env create -f environment.yaml
conda activate ssl_antispoofing
pip install -r requirements_clean.txt

# Or plain venv
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_clean.txt
```

2) Configure dataset/protocol paths. Copy a template and edit:
```bash
cp example_configs/aasist_asv19.env.example sample.env
# or copy another template for your dataset
```
`config.py` automatically loads `sample.env` at startup, so keep it in the repo root.

Required fields in `sample.env`:
- `SSL_DATABASE_PATH` - root that contains your audio (train/dev/eval).
- `SSL_PROTOCOLS_PATH` - folder with protocol files.
- `SSL_TRAIN_PROTOCOL`, `SSL_DEV_PROTOCOL`, `SSL_EVAL_PROTOCOL` - filenames only.
- `SSL_OUTPUT_PATH` - where logs/checkpoints will be written (`./logs` is fine).
- Optional schema tweaks: `SSL_PROTOCOL_DELIMITER`, `SSL_PROTOCOL_KEY_COL`, `SSL_PROTOCOL_SRC_COL`, `SSL_PROTOCOL_LABEL_COL` if your protocol columns differ from ASVspoof2019.

Example ASVspoof layout:
```
/data/ASVspoof2019_LA/
  ASVspoof2019_LA_train/flac/*.flac
  ASVspoof2019_LA_dev/flac/*.flac
  ASVspoof2019_LA_eval/flac/*.flac
  ASVspoof2019_LA_cm_protocols/
    ASVspoof2019.LA.cm.train.trn.txt
    ASVspoof2019.LA.cm.dev.trl.txt
    ASVspoof2019.LA.cm.eval.trl.txt
```

3) (Optional) Sanity-check your install:
```bash
python verify_env.py   # installs any missing requirements listed in requirements.txt
```

## Train
The env file sets dataset paths, protocol schema, and `SSL_MODEL_ARCH` (`aasist`, `sls`, `xlsrmamba`). CLI flags cover SSL upstream, epochs, etc.
```bash
python main2.py \
  --ssl_model wavlm_large \
  --batch_size 14 \
  --num_epochs 50 \
  --lr 1e-6 \
  --weight_decay 1e-4 \
  --comment exp1
```
Outputs go to `logs/model_<loss>_<epochs>_<batch>_<arch>_<dataset>_<ssl>_<timestamp>/` with TensorBoard logs and checkpoints (`epoch_*.pth`, `last.pth`).

## Evaluate a checkpoint
Set `SSL_MODE=eval` (in `sample.env`) or pass `--model_path` to load a specific checkpoint.
```bash
# Using env values (mode=eval, checkpoint set via SSL_PRETRAINED_CHECKPOINT in sample.env)
python main2.py --ssl_model wavlm_large

# Or ad-hoc checkpoint path
SSL_MODE=eval python main2.py --ssl_model wavlm_large --model_path logs/<run>/epoch_050_0.123.pth
```
Evaluation writes scores to `logs/<run>/metrics/dev_score.txt` and prints EER.

## Single-file inference
```bash
python inference_single.py \
  --audio_path path/to/example.flac \
  --checkpoint logs/<run>/last.pth \
  --model_arch aasist \
  --ssl_model wavlm_large \
  --algo 5 \
  --device cuda:0 \
  --cut 192000
```
Prints a spoof/bonafide prediction and class probabilities.

## Streamlit demo
Provide a trained checkpoint path and run:
```bash
streamlit run app_streamlit.py --server.headless true
```
Upload a `.wav`/`.flac` file in the UI; results show predicted label and scores.

## Optional utilities
- `validate_protocol_files.py` - strips protocol entries that do not have matching audio files (edit paths inside the script before running).
- `create_subset.py`, `analyze_scores.py`, `viz_scores.py`, `umap_embed.py` - helper scripts for data curation and plotting (see each file for usage).

## Tips for new runs
- Keep a separate `sample.env` per experiment; switch by renaming or editing before launch.
- First run of a new SSL upstream downloads weights via `s3prl` (requires network).
- If you see protocol field mismatches, adjust `SSL_PROTOCOL_*` columns to your format.
- Use small batch sizes first to confirm IO works, then scale up to fit GPU memory.
