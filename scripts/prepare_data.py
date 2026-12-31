"""Build the complete E4 train/validation cache directly from Slakh MIDI."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from music_world_model.checkpoint import load_symbolic_codec
from music_world_model.config import load_config, load_data_config
from music_world_model.data import (
    file_sha256 as digest,
    write_json,
    read_json,
    frozen_datasets,
)
from music_world_model.representations.extract import (
    extract_slakh2100_track,
    extract_source_controls,
)
from music_world_model.representations.schema import SegmentSpec


def resolve_root(path):
    root = Path(path).resolve()
    if (root / "train").is_dir():
        return root
    candidates = list(root.glob("**/slakh2100_flac_redux"))
    if len(candidates) != 1:
        raise ValueError("Expected one Slakh root containing train/validation/test")
    return candidates[0]


def source_fingerprint(track):
    return {
        str(p.relative_to(track)): digest(p)
        for p in sorted(track.rglob("*"))
        if p.is_file() and (p.suffix == ".mid" or p.name == "metadata.yaml")
    }


def phrase_start_bars(controls):
    # Non-overlapping 8-bar phrases; never join across filtered bar gaps.
    chosen, next_bar = [], -1
    for bar in sorted(controls):
        if bar < next_bar or not all(bar + k * 2 in controls for k in range(4)):
            continue
        chosen.append(bar)
        next_bar = bar + 8
    return chosen


@torch.no_grad()
def encode_song(track, split, codec, device, batch_size):
    source_controls = extract_source_controls(str(track), SegmentSpec())
    chosen = phrase_start_bars(source_controls)
    if not chosen:
        return None
    requested = [bar + k * 2 for bar in chosen for k in range(4)]
    examples = {
        e.start_bar: e
        for e in extract_slakh2100_track(str(track), split, start_bars=requested)
    }
    # Keep source-defined phrase IDs even if quantization empties a segment.
    symbols = np.stack(
        [
            (
                np.rint(examples[bar].segment_tensor * 127).astype(np.uint8)
                if bar in examples
                else np.zeros((6, 32, 128, 3), dtype=np.uint8)
            )
            for bar in requested
        ]
    )
    zs = []
    for i in range(0, len(symbols), batch_size):
        x = torch.from_numpy(symbols[i : i + batch_size].astype(np.float32) / 127.0).to(
            device
        )
        encoded = codec.encoder(x)
        z = encoded["latent"] if isinstance(encoded, dict) else encoded
        zs.append(z.float().cpu().numpy())
    controls = np.stack([source_controls[bar] for bar in requested])
    return dict(
        latents=np.concatenate(zs).reshape(len(chosen), 4, -1),
        controls=controls.reshape(len(chosen), 4, 8),
        segments=symbols.reshape(len(chosen), 4, *symbols.shape[1:]),
        start_bars=np.array(chosen, dtype=np.int32),
    )


def window_records(name, bars, controls, split, codec_hash, extraction_hash):
    """Five future phrases, eight stored prefix slots; gaps split sequences."""
    cuts = np.r_[0, np.flatnonzero(np.diff(bars) != 8) + 1, len(bars)]
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        lo, hi = int(lo), int(hi)
        for target in range(int(lo), int(hi) - 4):
            history = list(range(max(int(lo), target - 8), target))
            history = [-1] * (8 - len(history)) + history
            previous = target - 1 if target > lo else -1
            yield dict(
                song_id=name.removesuffix(".npz"),
                phrase_id=target,
                sample_id=f"{name}:{int(bars[target])}",
                position=int(bars[target]),
                shard=name,
                current_index=previous,
                target_index=target,
                history_indices=history,
                split=split,
                real_prefix=target > lo,
                action=(
                    controls[target].mean(0)
                    - (controls[previous].mean(0) if previous >= 0 else 0)
                ).tolist(),
                controls=controls[target].tolist(),
                codec_sha256=codec_hash,
                extract_sha256=extraction_hash,
            )


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--config", default="configs/e4.json")
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    config = load_config(args.config)
    codec_path = args.codec_checkpoint or Path(config["codec_checkpoint"])
    codec_hash = digest(codec_path)
    if codec_hash != config["codec_sha256"]:
        raise ValueError("Use the accepted frozen E4 codec specified by the config")
    root = resolve_root(args.input_root)
    for split in ("train", "validation"):
        if not list((root / split).glob("Track*")):
            raise ValueError(f"Missing {split} songs under {root}")
    out = args.output_root.resolve()
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    codec, _ = load_symbolic_codec(codec_path)
    codec.to(args.device).eval().requires_grad_(False)
    extraction_hash = digest(
        Path(__file__).resolve().parents[1]
        / "music_world_model/representations/extract.py"
    )
    manifest = dict(
        format="mwm-e4-phrase-cache-v1",
        codec_sha256=codec_hash,
        extract_sha256=extraction_hash,
        splits=["train", "validation"],
        segment_bars=2,
        phrase_members=4,
        symbol_scale=127,
        latent_dim=10496,
        precision="FP32; TF32 disabled",
        # Keep generated manifests portable; local filesystem roots are not
        # part of the public provenance record.
        source_root="<external-dataset-root>",
        codec_checkpoint="checkpoints/codec.pt",
        prepare_sha256=digest(__file__),
    )
    write_json(out / "manifest.json", manifest)
    complete, all_ids, split_names = {}, {}, {}
    for split in ("train", "validation"):
        folder = out / split
        folder.mkdir()
        rows, excluded, windows = [], [], []
        songs = sorted((root / split).glob("Track*"))
        split_names[split] = {song.name for song in songs}
        for number, song in enumerate(songs, 1):
            data = encode_song(song, split, codec, args.device, args.batch_size)
            if data is None:
                excluded.append(
                    dict(
                        song=song.name, reason="No valid nonempty contiguous 4/4 phrase"
                    )
                )
                continue
            path = folder / (song.name + ".npz")
            np.savez(path, **data)
            rows.append(
                dict(
                    song=song.name,
                    file=path.name,
                    phrases=len(data["latents"]),
                    shard_sha256=digest(path),
                    codec_sha256=codec_hash,
                    extract_sha256=extraction_hash,
                    source_sha256=source_fingerprint(song),
                )
            )
            windows.extend(
                window_records(
                    path.name,
                    data["start_bars"],
                    data["controls"],
                    split,
                    codec_hash,
                    extraction_hash,
                )
            )
            if number % 50 == 0:
                print(
                    json.dumps(dict(split=split, songs=number, total=len(songs))),
                    flush=True,
                )
        write_json(folder / "index.json", rows)
        write_json(folder / "excluded.json", excluded)
        with (folder / "windows.jsonl").open("w") as stream:
            for row in windows:
                stream.write(json.dumps(row) + "\n")
        ids = [row["sample_id"] for row in windows if row["real_prefix"]]
        all_ids[split] = ids
        complete[split] = dict(
            songs=len(rows),
            segments=sum(row["phrases"] * 4 for row in rows),
            windows=len(windows),
            real_prefix_windows=len(ids),
            index_sha256=digest(folder / "index.json"),
            windows_sha256=digest(folder / "windows.jsonl"),
        )
    if split_names["train"] & split_names["validation"]:
        raise ValueError("Song IDs overlap between train and validation")
    write_json(out / "complete.json", complete)
    write_json(out / "validation_ids.json", all_ids["validation"])
    # The public release fixes the validation cohort and expected full-data counts.
    data_config = load_data_config(config["cache_config"])
    data_config["data"]["cache"] = str(out)
    train, validation, indices = frozen_datasets(data_config)
    write_json(
        out / "audit.json",
        dict(
            status="passed",
            training_windows=len(train),
            validation_windows=len(indices),
            validation_songs=len({validation.windows[i]["shard"] for i in indices}),
            codec_sha256=codec_hash,
            splits=complete,
        ),
    )
    print(
        json.dumps(dict(status="complete", output=str(out), splits=complete)),
        flush=True,
    )


if __name__ == "__main__":
    main()
