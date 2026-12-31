import os
from typing import Any, Dict, Iterable

import numpy as np

from ..action_interface import action_mask
from .phrase_sequence_dataset import PhraseSequenceDataset
from .slow_condition import load_segment_condition_lookup
from ..plans import build_structured_plan_targets


class StructuredPlanDataset:
    def __init__(
        self,
        root: str,
        latent_root: str,
        split: str,
        context_len: int = 2,
        phrase_stride_bars: int = 8,
        target_key: str = "phrase_global_mean",
        rollout_horizon: int = 4,
        slow_root: str | None = None,
        slow_target_key: str = "phrase_global_mean",
        include_song_ids: Iterable[str] | None = None,
        exclude_song_ids: Iterable[str] | None = None,
    ):
        self.root = root
        self.latent_root = latent_root
        self.split = split
        self.slow_root = str(slow_root or root)
        self.slow_target_key = str(slow_target_key)
        self.base = PhraseSequenceDataset(
            root,
            split,
            context_len=context_len,
            phrase_stride_bars=phrase_stride_bars,
            target_key=target_key,
            rollout_horizon=rollout_horizon,
            include_song_ids=include_song_ids,
            exclude_song_ids=exclude_song_ids,
        )
        self.segment_slow_lookup = load_segment_condition_lookup(self.slow_root, split, self.slow_target_key)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.base[index]
        raw = self.base.samples[index]
        context_relative_paths = [item["relative_path"] for item in raw["context"]]
        target_payload = np.load(
            os.path.join(self.base.root, self.base.split, raw["target"]["relative_path"]),
            allow_pickle=True,
        ).item()
        context_last_payload = np.load(
            os.path.join(self.base.root, self.base.split, raw["context"][-1]["relative_path"]),
            allow_pickle=True,
        ).item()
        context_segment_paths = list(context_last_payload["segment_relative_paths"])
        future_segment_paths = list(target_payload["segment_relative_paths"])
        sample["context_member_controls"] = np.stack(
            [
                np.asarray(
                    np.load(os.path.join(self.base.root, self.base.split, item["relative_path"]), allow_pickle=True).item()[
                        "member_controls"
                    ],
                    dtype=np.float32,
                )
                for item in raw["context"]
            ],
            axis=0,
        )
        sample["context_last_member_controls"] = np.asarray(sample["context_member_controls"][-1], dtype=np.float32)
        sample["target_logged_action"] = np.asarray(sample["target_member_controls"], dtype=np.float32) - sample[
            "context_last_member_controls"
        ]
        sample["context_phrase_member_control"] = np.asarray(
            sample["context_last_member_controls"].mean(axis=0), dtype=np.float32
        )
        sample["target_phrase_member_control"] = np.asarray(
            np.asarray(sample["target_member_controls"], dtype=np.float32).mean(axis=0), dtype=np.float32
        )
        sample["target_phrase_action"] = (
            sample["target_phrase_member_control"] - sample["context_phrase_member_control"]
        )
        sample["target_action_mask"] = action_mask(sample["target_logged_action"])
        sample["target_member_segments"] = np.stack(
            [
                np.asarray(
                    np.load(os.path.join(self.latent_root, self.base.split, rel_path), allow_pickle=True).item()["segment_tensor"],
                    dtype=np.float32,
                )
                for rel_path in target_payload["segment_relative_paths"]
            ],
            axis=0,
        )
        missing_paths = [rel_path for rel_path in context_segment_paths + future_segment_paths if rel_path not in self.segment_slow_lookup]
        if missing_paths:
            raise KeyError(
                f"Missing slow-condition lookup entries for {len(missing_paths)} segment(s); "
                f"first missing path: {missing_paths[0]}"
            )
        sample["observed_context_slow"] = np.stack(
            [np.asarray(self.segment_slow_lookup[rel_path], dtype=np.float32) for rel_path in context_segment_paths],
            axis=0,
        )
        sample["oracle_future_slow"] = np.stack(
            [np.asarray(self.segment_slow_lookup[rel_path], dtype=np.float32) for rel_path in future_segment_paths],
            axis=0,
        )
        sample["context_relative_paths"] = context_relative_paths
        sample["context_segment_relative_paths"] = context_segment_paths
        sample["future_relative_paths"] = [item["relative_path"] for item in raw["future"]]
        sample["future_segment_relative_paths"] = future_segment_paths
        sample["window_start_bar"] = int(raw["context"][0]["phrase_start_bar"])
        sample["target_start_bar"] = int(raw["target"]["phrase_start_bar"])
        sample.update(build_structured_plan_targets(sample))
        return sample
