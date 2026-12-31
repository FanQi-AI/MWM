import json
import os
from typing import Any, Dict, List, Optional

import numpy as np


class SegmentDataset:
    def __init__(self, root: str, split: str):
        self.root = root
        self.split = split
        self.samples: List[Dict[str, Any]] = []

        split_dir = os.path.join(root, split)
        index_path = os.path.join(split_dir, "index.jsonl")
        if os.path.isfile(index_path):
            with open(index_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        self.samples.append(json.loads(line))
        else:
            for name in sorted(os.listdir(split_dir)):
                if name.endswith(".npy"):
                    self.samples.append({"relative_path": name})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = dict(self.samples[index])
        sample_path = os.path.join(self.root, self.split, item["relative_path"])
        payload = np.load(sample_path, allow_pickle=True).item()
        item.update(payload)
        return item

    def maybe_torch_item(self, index: int) -> Dict[str, Any]:
        item = self[index]
        try:
            import torch
        except Exception:
            return item
        item["segment_tensor"] = torch.from_numpy(item["segment_tensor"]).float()
        return item
