#!/usr/bin/env python3
"""
cattle_biometric.config — Centralized configuration with pinned version defaults.

All version pins are chosen for PyTorch 2.x / timm 1.0.x / pytorch-metric-learning 2.1.x
compatibility. Override via environment variables or a YAML config file.
"""

import os
from typing import Dict, Any, Optional
import yaml


DEFAULTS: Dict[str, Any] = {
    "seed": 42,
    "num_workers": 4,
    "pin_memory": True,
    "batch_size": 16,
    "embedding_dim": 512,
    "backbone": "efficientnet_v2_s",
    "loss": "arcface",
    "arcface_margin": 0.5,
    "arcface_scale": 30.0,
    "muzzle_crop_size": (224, 224),
    "face_crop_size": (224, 224),
    "train_weights": [1.0, 1.0, 1.0],  # class weights for ArcFace
    "optimizer": "adamw",
    "lr": 1e-4,
    "weight_decay": 1e-2,
    "epochs": 50,
    "grad_clip_norm": 1.0,
    "use_amp": True,
    "dataset_dir": "",
    "model_dir": "checkpoints",
    "val_split": 0.2,
    "test_split": 0.1,
    # Fusion defaults (Stage 3)
    "muzzle_weight": 0.7,
    "face_weight": 0.3,
    "similarity_threshold": 0.6,
    # Augmentation defaults
    "color_jitter_p": 0.5,
    "coarse_dropout_p": 0.5,
    "random_erase_p": 0.3,
}


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load config from YAML file, merged with defaults and env overrides."""
    config = dict(DEFAULTS)

    if path and os.path.exists(path):
        with open(path, "r") as f:
            user_cfg = yaml.safe_load(f)
        if user_cfg:
            config = {**config, **user_cfg}

    # Apply environment variable overrides (UPPER_SNAKE_CASE mapping)
    for key in DEFAULTS:
        env_key = key.upper().replace("_", "")
        # Pad with _ for env var compat: SEED -> SEED is fine, EMBEDDING_DIM -> EMBEDDING_DIM
        val = os.getenv(env_key)
        if val is not None:
            # Try type conversion
            if isinstance(DEFAULTS[key], bool):
                config[key] = val.lower() in ("1", "true", "yes", "on")
            elif isinstance(DEFAULTS[key], (int, float)):
                config[key] = type(DEFAULTS[key])(val)
            else:
                config[key] = val

    return config


def get_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Convenience wrapper: load config, respecting path or defaults+env."""
    return load_config(path)