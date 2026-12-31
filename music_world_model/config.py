"""Resolve public configuration paths relative to their JSON file."""

from pathlib import Path
import torch
from .data import read_json


def load_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    for key in (
        "codec_checkpoint",
        "normalization",
        "control_statistics",
        "cache_config",
        "objective_config",
    ):
        config[key] = str((path.parent / config[key]).resolve())
    return config


def load_data_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    for key in ("cache", "training_ids", "validation_ids"):
        if key in config["data"]:
            config["data"][key] = str((path.parent / config["data"][key]).resolve())
    return config


def load_statistics(config):
    latent = read_json(config["normalization"])
    control = read_json(config["control_statistics"])
    return {
        name: torch.tensor((latent | control)[name], dtype=torch.float32)
        for name in ("latent_mean", "latent_std", "control_mean", "control_std")
    }
