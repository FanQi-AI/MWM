"""Song-isolated E4 cache reader with verified window manifests."""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    temporary.replace(path)


class PhraseDataset:
    """Use windows.jsonl verbatim, including zero-prefix TRAIN windows.

    ``indices`` remain original corpus indices. Filtering real prefixes is an
    explicit evaluation-cohort operation and never changes the training index.
    """

    def __init__(self, root, split, *, preload=False):
        if split not in ("train", "validation"):
            raise ValueError("Only frozen train/validation splits are supported")
        self.root, self.split = Path(root), split
        self.manifest = read_json(self.root / "manifest.json")
        self.rows = read_json(self.root / split / "index.json")
        self.windows = [
            json.loads(line)
            for line in (self.root / split / "windows.jsonl").read_text().splitlines()
        ]
        if not self.windows or len({row["sample_id"] for row in self.windows}) != len(
            self.windows
        ):
            raise ValueError("Frozen windows must have unique, nonempty IDs")
        names = {row["file"] for row in self.rows}
        for row in self.windows:
            if row["split"] != split or row["shard"] not in names:
                raise ValueError("Window split/shard differs from the frozen index")
            for key in ("codec_sha256", "extract_sha256"):
                if row[key] != self.manifest[key]:
                    raise ValueError(f"Window provenance differs: {key}")
        self._cache, self._grids = OrderedDict(), OrderedDict()
        self.preload = bool(preload)
        if preload:
            for row in self.rows:
                self._load(row["file"])

    def __len__(self):
        return len(self.windows)

    @property
    def window_ids(self):
        return [row["sample_id"] for row in self.windows]

    @property
    def continuation_indices(self):
        return [i for i, row in enumerate(self.windows) if row["real_prefix"]]

    def _load(self, name):
        if name not in self._cache:
            with np.load(self.root / self.split / name, allow_pickle=False) as archive:
                self._cache[name] = {
                    key: archive[key] for key in ("latents", "controls", "start_bars")
                }
            if not self.preload and len(self._cache) > 8:
                self._cache.popitem(last=False)
        self._cache.move_to_end(name)
        return self._cache[name]

    def _grid(self, name):
        if name not in self._grids:
            with np.load(self.root / self.split / name, allow_pickle=False) as archive:
                self._grids[name] = archive["segments"]
            if len(self._grids) > 4:
                self._grids.popitem(last=False)
        self._grids.move_to_end(name)
        return self._grids[name]


def frozen_datasets(config, *, preload_train=False):
    settings = config["data"]
    root = Path(settings["cache"])
    complete = read_json(root / "complete.json")
    for split in ("train", "validation"):
        for filename, key in (
            ("index.json", "index_sha256"),
            ("windows.jsonl", "windows_sha256"),
        ):
            if file_sha256(root / split / filename) != complete[split][key]:
                raise ValueError(f"Frozen {split} {filename} hash mismatch")
    train, validation = PhraseDataset(
        root, "train", preload=preload_train
    ), PhraseDataset(root, "validation")
    if {row["song"] for row in train.rows} & {row["song"] for row in validation.rows}:
        raise ValueError("Training and validation songs overlap")
    if "training_ids" in settings and train.window_ids != read_json(
        settings["training_ids"]
    ):
        raise ValueError(
            "Training ordered window IDs differ from the frozen full-data cohort"
        )
    indices = validation.continuation_indices
    ids = [validation.windows[i]["sample_id"] for i in indices]
    expected_ids = read_json(settings["validation_ids"])
    if ids != expected_ids:
        raise ValueError(
            "Validation ordered window IDs differ from the frozen continuation cohort"
        )
    if (
        len(train) != settings["training_windows"]
        or len(indices) != settings["validation_windows"]
    ):
        raise ValueError("Frozen training/validation window counts changed")
    if (
        len({validation.windows[i]["shard"] for i in indices})
        != settings["validation_songs"]
    ):
        raise ValueError("Frozen validation song count changed")
    return train, validation, indices
