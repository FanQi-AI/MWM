import json
import os
from typing import Any, Dict, Iterable, List

import numpy as np


class PhraseSequenceDataset:
    def __init__(
        self,
        root: str,
        split: str,
        context_len: int = 2,
        phrase_stride_bars: int = 8,
        target_key: str = "phrase_latent_mean",
        rollout_horizon: int = 1,
        include_song_ids: Iterable[str] | None = None,
        exclude_song_ids: Iterable[str] | None = None,
    ):
        self.root = root
        self.split = split
        self.context_len = int(context_len)
        self.phrase_stride_bars = int(phrase_stride_bars)
        self.target_key = str(target_key)
        self.rollout_horizon = int(rollout_horizon)
        self.samples: List[Dict[str, Any]] = []
        include_song_ids_set = set(str(song_id) for song_id in include_song_ids) if include_song_ids is not None else None
        exclude_song_ids_set = set(str(song_id) for song_id in exclude_song_ids) if exclude_song_ids is not None else None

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
            song_id = str(row["song_id"])
            if include_song_ids_set is not None and song_id not in include_song_ids_set:
                continue
            if exclude_song_ids_set is not None and song_id in exclude_song_ids_set:
                continue
            by_song.setdefault(row["song_id"], []).append(row)

        for song_id, items in by_song.items():
            ordered = sorted(items, key=lambda row: int(row["phrase_start_bar"]))
            bar_to_item = {int(item["phrase_start_bar"]): item for item in ordered}
            starts = sorted(bar_to_item.keys())
            for start_bar in starts:
                context = []
                valid = True
                for step in range(self.context_len):
                    bar = start_bar + step * self.phrase_stride_bars
                    item = bar_to_item.get(bar)
                    if item is None:
                        valid = False
                        break
                    context.append(item)
                future = []
                for step in range(self.rollout_horizon):
                    bar = start_bar + (self.context_len + step) * self.phrase_stride_bars
                    item = bar_to_item.get(bar)
                    if item is None:
                        valid = False
                        break
                    future.append(item)
                if not valid:
                    continue
                self.samples.append(
                    {
                        "song_id": song_id,
                        "context": context,
                        "target": future[0],
                        "future": future,
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        sample = self.samples[index]
        context_phrase_latents = []
        context_phrase_controls = []
        for item in sample["context"]:
            payload = np.load(os.path.join(self.root, self.split, item["relative_path"]), allow_pickle=True).item()
            context_phrase_latents.append(np.asarray(payload["phrase_latent_mean"], dtype=np.float32))
            control_summary = np.concatenate(
                [
                    np.asarray(
                        [
                            float(payload["tempo_mean"]),
                            float(payload["density_mean"]),
                            float(payload["density_std"]),
                        ],
                        dtype=np.float32,
                    ),
                    np.asarray(payload["instrumentation_mean"], dtype=np.float32),
                ],
                axis=0,
            )
            context_phrase_controls.append(control_summary)
        target_payload = np.load(os.path.join(self.root, self.split, sample["target"]["relative_path"]), allow_pickle=True).item()
        context_payloads = [
            np.load(os.path.join(self.root, self.split, item["relative_path"]), allow_pickle=True).item()
            for item in sample["context"]
        ]
        out = {
            "song_id": sample["song_id"],
            "context_phrase_latents": np.stack(context_phrase_latents, axis=0),
            "context_phrase_controls": np.stack(context_phrase_controls, axis=0),
            "target_phrase_latent": np.asarray(target_payload[self.target_key], dtype=np.float32),
            "target_phrase_delta": np.asarray(target_payload[self.target_key], dtype=np.float32)
            - np.asarray(
                np.load(
                    os.path.join(self.root, self.split, sample["context"][-1]["relative_path"]),
                    allow_pickle=True,
                ).item()[self.target_key],
                dtype=np.float32,
            ),
            "target_phrase_control": np.concatenate(
                [
                    np.asarray(
                        [
                            float(target_payload["tempo_mean"]),
                            float(target_payload["density_mean"]),
                            float(target_payload["density_std"]),
                        ],
                        dtype=np.float32,
                    ),
                    np.asarray(target_payload["instrumentation_mean"], dtype=np.float32),
                ],
                axis=0,
            ),
            "target_member_latents": np.asarray(target_payload["member_latents"], dtype=np.float32),
            "target_member_controls": np.asarray(target_payload["member_controls"], dtype=np.float32),
            "context_member_latents": np.stack(
                [
                    np.asarray(payload["member_latents"], dtype=np.float32) for payload in context_payloads
                ],
                axis=0,
            ),
            "context_target_latents": np.stack(
                [
                    np.asarray(payload[self.target_key], dtype=np.float32) for payload in context_payloads
                ],
                axis=0,
            ),
        }
        if "phrase_global_mean" in target_payload:
            out["target_aux_phrase_latent"] = np.asarray(target_payload["phrase_global_mean"], dtype=np.float32)
            out["context_aux_target_latents"] = np.stack(
                [np.asarray(payload["phrase_global_mean"], dtype=np.float32) for payload in context_payloads],
                axis=0,
            )
        if "phrase_local_mean" in target_payload:
            out["target_aux_local_latent"] = np.asarray(target_payload["phrase_local_mean"], dtype=np.float32)
            out["context_aux_local_latents"] = np.stack(
                [np.asarray(payload["phrase_local_mean"], dtype=np.float32) for payload in context_payloads],
                axis=0,
            )
        if self.rollout_horizon > 1:
            future_payloads = [
                np.load(os.path.join(self.root, self.split, item["relative_path"]), allow_pickle=True).item()
                for item in sample["future"]
            ]
            out["future_phrase_latents"] = np.stack(
                [np.asarray(payload[self.target_key], dtype=np.float32) for payload in future_payloads],
                axis=0,
            )
            out["future_phrase_deltas"] = np.stack(
                [
                    np.asarray(payload[self.target_key], dtype=np.float32)
                    - np.asarray(
                        np.load(
                            os.path.join(self.root, self.split, sample["context"][-1]["relative_path"]) if idx == 0
                            else os.path.join(self.root, self.split, sample["future"][idx - 1]["relative_path"]),
                            allow_pickle=True,
                        ).item()[self.target_key],
                        dtype=np.float32,
                    )
                    for idx, payload in enumerate(future_payloads)
                ],
                axis=0,
            )
            out["future_phrase_controls"] = np.stack(
                [
                    np.concatenate(
                        [
                            np.asarray(
                                [
                                    float(payload["tempo_mean"]),
                                    float(payload["density_mean"]),
                                    float(payload["density_std"]),
                                ],
                                dtype=np.float32,
                            ),
                            np.asarray(payload["instrumentation_mean"], dtype=np.float32),
                        ],
                        axis=0,
                    )
                    for payload in future_payloads
                ],
                axis=0,
            )
        return out
