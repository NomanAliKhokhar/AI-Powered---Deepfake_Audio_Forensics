"""
config.py
---------
Configuration management for spoof_SUPERB.

This file defines the Config dataclass, which centralizes all configuration options
for model architecture, dataset selection, file paths, training/evaluation modes, and device settings.

Environment variables can override default values for flexible deployment.

Classes:
    Config: Main configuration class with properties for protocol paths and model saving.

Usage:
    Import cfg from this file to access configuration throughout the project.
    Example:
        from config import cfg
        print(cfg.model_arch)

Configuration Options:
    model_arch: Backend Model architecture to use ('aasist', 'sls', 'linear_head').
    dataset: Name of the dataset(s) used for training. Used for naming conventions.
    database_path: Root directory containing audio data.
    protocols_path: Directory containing protocol files.
    train_protocol: Filename for training protocol.
    dev_protocol: Filename for development protocol.
    mode: 'train' or 'eval' to set the running mode.
    save_dir: Directory to save models and logs.
    model_name: Name/tag for the current model run.
    cuda_device: CUDA device string (e.g., 'cuda:0').
    pretrained_checkpoint: Optional path to a pretrained model checkpoint.

Methods:
    train_protocol_path: Returns full path to training protocol file.
    dev_protocol_path: Returns full path to development protocol file.
    model_save_path: Returns directory path for saving model checkpoints.
    prepare_dirs: Creates necessary directories for saving outputs.

Environment Variables:
    SSL_MODEL_ARCH
    SSL_DATABASE_PATH
    SSL_PROTOCOLS_PATH
    SSL_MODE
    SSL_MODEL_NAME
    CUDA_DEVICE
    SSL_PRETRAINED_CHECKPOINT
"""

from dataclasses import dataclass
from typing import Optional, Literal
import os
from dotenv import load_dotenv

load_dotenv('sample.env')

@dataclass
class Config:
    # Model architecture options
    model_arch: Literal['aasist', 'sls', 'xlsrmamba'] = os.getenv('SSL_MODEL_ARCH', 'sls')

    # Dataset name
    dataset: str = os.getenv('SSL_DATASET_NAME', 'ASV19')

    # Paths (prefer .env values, fallback to default)
    database_path: str = os.getenv('SSL_DATABASE_PATH', '/data/Data/')
    protocols_path: str = os.getenv('SSL_PROTOCOLS_PATH', '/data/Data/protocols/')
    train_protocol: str = os.getenv('SSL_TRAIN_PROTOCOL', 'ASVspoof2019_train_protocol.txt')
    dev_protocol: str = os.getenv('SSL_DEV_PROTOCOL', 'ASVspoof2019_dev_protocol.txt')
    eval_protocol: str = os.getenv('SSL_EVAL_PROTOCOL', 'ASVspoof2019_eval_protocol.txt')

    # Training mode and model info
    mode: Literal['train', 'eval'] = os.getenv('SSL_MODE', 'train')
    model_name: str = os.getenv('SSL_MODEL_NAME', 'sls_ASV19')
    cuda_device: str = os.getenv('CUDA_DEVICE', 'cuda:0')

    # Checkpoint and save paths
    pretrained_checkpoint: Optional[str] = os.getenv('SSL_PRETRAINED_CHECKPOINT', None)
    save_dir: str = os.getenv('SSL_OUTPUT_PATH', './logs')

    # Protocol format
    protocol_delimiter: Optional[str] = os.getenv('SSL_PROTOCOL_DELIMITER', " ")
    protocol_key_column: int = int(os.getenv('SSL_PROTOCOL_KEY_COL', 0))
    protocol_src_column: int = int(os.getenv('SSL_PROTOCOL_SRC_COL', 3))
    protocol_label_column: int = int(os.getenv('SSL_PROTOCOL_LABEL_COL', 4))

    train_data_path: str = ""
    dev_data_path: str = ""
    eval_data_path: str = ""

    @property
    def train_protocol_path(self) -> str:
        return os.path.join(self.protocols_path, self.train_protocol)

    @property
    def dev_protocol_path(self) -> str:
        return os.path.join(self.protocols_path, self.dev_protocol)

    @property
    def eval_protocol_path(self) -> str:
        return os.path.join(self.protocols_path, self.eval_protocol)

    @property
    def model_save_path(self) -> str:
        return os.path.join(self.save_dir, self.model_name)

    def prepare_dirs(self):
        os.makedirs(self.save_dir, exist_ok=True)
        os.makedirs(self.model_save_path, exist_ok=True)



cfg = Config()

print("Loaded configuration:")
print(" - Database path:", cfg.database_path)
print(" - Protocols path:", cfg.protocols_path)
print(" - Train protocol:", cfg.train_protocol)
print(" - CUDA device:", cfg.cuda_device)

cfg.model_arch = os.getenv('SSL_MODEL_ARCH', cfg.model_arch)
cfg.database_path = os.getenv('SSL_DATABASE_PATH', cfg.database_path)
cfg.protocols_path = os.getenv('SSL_PROTOCOLS_PATH', cfg.protocols_path)
cfg.train_protocol = os.getenv('SSL_TRAIN_PROTOCOL', cfg.train_protocol)
cfg.dev_protocol = os.getenv('SSL_DEV_PROTOCOL', cfg.dev_protocol)
cfg.cuda_device = os.getenv('CUDA_DEVICE', cfg.cuda_device)
cfg.mode = os.getenv('SSL_MODE', cfg.mode)
cfg.model_name = os.getenv('SSL_MODEL_NAME', cfg.model_name)
env_ckpt = os.getenv('SSL_PRETRAINED_CHECKPOINT')
if env_ckpt:
    cfg.pretrained_checkpoint = env_ckpt

# --- NEW: env overrides for protocol/trial schema ---
cfg.protocol_delimiter    = os.getenv('SSL_PROTOCOL_DELIMITER', cfg.protocol_delimiter)
cfg.protocol_key_column   = int(os.getenv('SSL_PROTOCOL_KEY_COL',  cfg.protocol_key_column))
cfg.protocol_label_column = int(os.getenv('SSL_PROTOCOL_SRC_COL', cfg.protocol_src_column))
cfg.protocol_label_column = int(os.getenv('SSL_PROTOCOL_LABEL_COL', cfg.protocol_label_column))

# cfg.trial_delimiter  = os.getenv('SSL_TRIAL_DELIMITER', cfg.trial_delimiter)
# cfg.trial_cols_utt   = int(os.getenv('SSL_TRIAL_UTT_COL',   cfg.trial_cols_utt))
# cfg.trial_cols_src   = int(os.getenv('SSL_TRIAL_SRC_COL',   cfg.trial_cols_src))
# cfg.trial_cols_label = int(os.getenv('SSL_TRIAL_LABEL_COL', cfg.trial_cols_label))
# ----------------------------------------------------

cfg.prepare_dirs()
