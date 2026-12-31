import json
import os
from typing import Dict, Tuple

import numpy as np


_SEGMENT_CONDITION_CACHE: Dict[Tuple[str, str, str], Dict[str, np.ndarray]] = {}


def load_segment_condition_lookup(phrase_root: str, split: str, target_key: str) -> Dict[str, np.ndarray]:
    cache_key = (phrase_root, split, target_key)
    cached = _SEGMENT_CONDITION_CACHE.get(cache_key)
    if cached is not None:
        return cached

    split_dir = os.path.join(phrase_root, split)
    index_path = os.path.join(split_dir, "index.jsonl")
    lookup: Dict[str, np.ndarray] = {}
    with open(index_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            payload = np.load(os.path.join(split_dir, row["relative_path"]), allow_pickle=True).item()
            phrase_state = np.asarray(payload[target_key], dtype=np.float32)
            for segment_relative_path in payload["segment_relative_paths"]:
                lookup[segment_relative_path] = phrase_state
    _SEGMENT_CONDITION_CACHE[cache_key] = lookup
    return lookup
