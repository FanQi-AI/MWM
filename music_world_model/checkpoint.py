"""Strict loader for the frozen hierarchical E4 codec."""

import torch
from .models.hierarchical_codec import HierarchicalMusicCodec
from .models.hierarchical_codec_adapter import HierarchicalCodecAdapter


def load_symbolic_codec(checkpoint_path, *, map_location="cpu"):
    saved = torch.load(
        checkpoint_path, map_location=map_location, weights_only=False, mmap=True
    )
    if saved.get("format") != "mwm-v4-hierarchical-codec":
        raise ValueError("Expected the hierarchical E4 codec checkpoint")
    codec = HierarchicalMusicCodec(**saved["config"])
    codec.load_state_dict(saved["model"], strict=True)
    return HierarchicalCodecAdapter(codec).eval().requires_grad_(False), saved
