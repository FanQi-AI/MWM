import json
import os
from typing import Any, Dict, List

import numpy as np

from .latent_sequence_dataset import _controls_from_item
from .slow_condition import load_segment_condition_lookup


class RolloutSequenceDataset:
    def __init__(
        self,
        root: str,
        split: str,
        context_len: int = 4,
        segment_stride_bars: int = 2,
        horizon: int = 4,
        slow_root: str = "",
        slow_target_key: str = "phrase_global_mean",
    ):
        self.root = root
        self.split = split
        self.context_len = int(context_len)
        self.segment_stride_bars = int(segment_stride_bars)
        self.horizon = int(horizon)
        self.slow_root = str(slow_root)
        self.slow_target_key = str(slow_target_key)
        self.samples: List[Dict[str, Any]] = []
        self.segment_slow_lookup = (
            load_segment_condition_lookup(self.slow_root, split, self.slow_target_key) if self.slow_root else None
        )

        split_dir = os.path.join(root, split)
        index_path = os.path.join(split_dir, "index.jsonl")
        rows = []
        with open(index_path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))

        by_song: Dict[str, List[Dict[str, Any]]] = {}
        for row in rows:
            by_song.setdefault(row["song_id"], []).append(row)

        for song_id, items in by_song.items():
            ordered = sorted(items, key=lambda row: int(row["start_bar"]))
            bar_to_item = {int(item["start_bar"]): item for item in ordered}
            starts = sorted(bar_to_item.keys())
            for start_bar in starts:
                context = []
                future = []
                valid = True
                total_needed = self.context_len + self.horizon
                for step in range(total_needed):
                    bar = start_bar + step * self.segment_stride_bars
                    if bar not in bar_to_item:
                        valid = False
                        break
                    if step < self.context_len:
                        context.append(bar_to_item[bar])
                    else:
                        future.append(bar_to_item[bar])
                if valid and self.segment_slow_lookup is not None:
                    candidate_items = context + future
                    if any(item["relative_path"] not in self.segment_slow_lookup for item in candidate_items):
                        valid = False
                if valid:
                    self.samples.append({"song_id": song_id, "context": context, "future": future})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        context_latents = []
        context_controls = []
        context_slow = []
        future_latents = []
        future_controls = []
        future_slow = []
        future_segments = []
        for item in sample["context"]:
            payload = np.load(os.path.join(self.root, self.split, item["relative_path"]), allow_pickle=True).item()
            context_latents.append(np.asarray(payload["latent"], dtype=np.float32))
            context_controls.append(_controls_from_item(payload))
            if self.segment_slow_lookup is not None:
                context_slow.append(np.asarray(self.segment_slow_lookup[item["relative_path"]], dtype=np.float32))
        for item in sample["future"]:
            payload = np.load(os.path.join(self.root, self.split, item["relative_path"]), allow_pickle=True).item()
            future_latents.append(np.asarray(payload["latent"], dtype=np.float32))
            future_controls.append(_controls_from_item(payload))
            if self.segment_slow_lookup is not None:
                future_slow.append(np.asarray(self.segment_slow_lookup[item["relative_path"]], dtype=np.float32))
            future_segments.append(np.asarray(payload["segment_tensor"], dtype=np.float32))
        out = {
            "song_id": sample["song_id"],
            "context_latents": np.stack(context_latents, axis=0),
            "context_controls": np.stack(context_controls, axis=0),
            "future_latents": np.stack(future_latents, axis=0),
            "future_controls": np.stack(future_controls, axis=0),
            "future_segments": np.stack(future_segments, axis=0),
        }
        if self.segment_slow_lookup is not None:
            out["context_slow"] = np.stack(context_slow, axis=0)
            out["future_slow"] = np.stack(future_slow, axis=0)
        return out
