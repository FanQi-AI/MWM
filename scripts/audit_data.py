"""Verify every song shard, the full window index, and song isolation."""

import argparse
from pathlib import Path
from music_world_model.config import load_config, load_data_config
from music_world_model.data import file_sha256, frozen_datasets, write_json
from scripts.train import batch


def audit(config_path, cache_root=None, codec_checkpoint=None):
    config = load_config(config_path)
    data_config = load_data_config(config["cache_config"])
    if cache_root is not None:
        data_config["data"]["cache"] = str(Path(cache_root).resolve())
    if codec_checkpoint is not None:
        config["codec_checkpoint"] = str(codec_checkpoint)
    if file_sha256(config["codec_checkpoint"]) != config["codec_sha256"]:
        raise ValueError("Frozen codec checksum mismatch")
    train, validation, indices = frozen_datasets(data_config)
    for dataset in (train, validation):
        if dataset.manifest["codec_sha256"] != config["codec_sha256"]:
            raise ValueError("Cache was encoded with a different codec")
        for row in dataset.rows:
            path = dataset.root / dataset.split / row["file"]
            if file_sha256(path) != row["shard_sha256"]:
                raise ValueError(f'Corrupt {dataset.split} shard: {row["file"]}')
        for start in range(0, len(dataset), 32):
            batch(
                dataset,
                list(range(start, min(start + 32, len(dataset)))),
                config["model"]["context_phrases"],
                "cpu",
            )
    return dict(
        status="passed",
        training_windows=len(train),
        validation_windows=len(indices),
        training_songs=len({row["shard"] for row in train.windows}),
        validation_songs=len({validation.windows[i]["shard"] for i in indices}),
        codec_sha256=config["codec_sha256"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e4.json")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = audit(args.config, args.cache_root, args.codec_checkpoint)
    if args.output.exists():
        raise FileExistsError(args.output)
    write_json(args.output, result)
    print(result)


if __name__ == "__main__":
    main()
