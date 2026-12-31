"""Verify complete fixed-budget training and actual unique sample coverage."""

import argparse
import hashlib
from pathlib import Path
from music_world_model.config import load_config, load_data_config
from music_world_model.data import PhraseDataset, file_sha256, read_json, write_json
import json


def coverage(config_path, train_dir, cache_root=None):
    config = load_config(config_path)
    data_config = load_data_config(config["cache_config"])
    root = cache_root or data_config["data"]["cache"]
    expected = set(PhraseDataset(root, "train").window_ids)
    train_dir = Path(train_dir)
    seen, steps, draws, order = set(), [], 0, hashlib.sha256()
    for line in (train_dir / "training.jsonl").read_text().splitlines():
        row = json.loads(line)
        if len(row["sample_ids"]) != config["training"]["effective_batch"] or len(
            set(row["sample_ids"])
        ) != len(row["sample_ids"]):
            raise ValueError(
                "Each update must draw the configured distinct window batch"
            )
        steps.append(row["step"])
        seen.update(row["sample_ids"])
        draws += len(row["sample_ids"])
        for sample_id in row["sample_ids"]:
            order.update((sample_id + "\n").encode())
    if steps != list(range(1, config["training"]["updates"] + 1)) or seen != expected:
        raise ValueError("Training is incomplete or did not cover all eligible windows")
    completion = read_json(train_dir / "completion.json")
    if completion["status"] != "completed" or completion["updates"] != len(steps):
        raise ValueError("Training completion record differs from the logged updates")
    if completion["data_order_sha256"] != order.hexdigest():
        raise ValueError("Data order checksum mismatch")
    return dict(
        status="passed",
        updates=len(steps),
        total_draws=draws,
        unique_windows=len(seen),
        eligible_windows=len(expected),
        unique_songs=len({key.split(":")[0] for key in seen}),
        coverage_fraction=1.0,
        data_order_sha256=order.hexdigest(),
        final_checkpoint_sha256=file_sha256(train_dir / "final.pt"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e4.json")
    parser.add_argument("--train-dir", required=True, type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = coverage(args.config, args.train_dir, args.cache_root)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
