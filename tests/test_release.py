"""Portable assets, gap-safe windows, isolation, and checkpoint identity."""

import json
import hashlib
from pathlib import Path
import shutil
import numpy as np
import pytest
import torch
import pretty_midi
from music_world_model.config import load_config, load_data_config, load_statistics
from music_world_model.data import file_sha256, frozen_datasets, write_json
from music_world_model.models.hierarchical_codec import HierarchicalMusicCodec
from music_world_model.world.restored_e4 import (
    RestoredConfig,
    RestoredE4World,
    save_restored,
    load_restored,
)
from scripts.prepare_data import window_records
from scripts.infer import cache_prefix
from scripts.coverage import coverage
from music_world_model.representations.extract import (
    extract_slakh2100_track,
    extract_source_controls,
)


def test_source_controls_preserve_notes_crossing_a_quantized_boundary(tmp_path):
    (tmp_path / "MIDI").mkdir()
    midi = pretty_midi.PrettyMIDI(initial_tempo=120, resolution=960)
    stem = pretty_midi.Instrument(program=0)
    # This note intersects bar 2 in seconds, but its quantized offset is 4 s.
    stem.notes.append(pretty_midi.Note(90, 60, 3.8, 4.01))
    stem.notes.append(pretty_midi.Note(90, 60, 20.0, 20.2))
    midi.instruments.append(stem)
    midi.write(str(tmp_path / "all_src.mid"))
    midi.write(str(tmp_path / "MIDI/S01.mid"))
    (tmp_path / "metadata.yaml").write_text(
        "stems:\n  S01:\n    midi_saved: true\n    inst_class: Piano\n"
    )
    controls = extract_source_controls(str(tmp_path))
    assert controls[2][1] == 1 / 32
    assert controls[2][2:].sum() == 1
    canonical = extract_slakh2100_track(str(tmp_path), "train", start_bars=[2])
    assert canonical == []


def test_config_paths_survive_relocation_and_changed_working_directory(
    tmp_path, monkeypatch
):
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "relocated source"
    for directory in ("configs", "assets"):
        shutil.copytree(root / directory, target / directory)
    monkeypatch.chdir(tmp_path)
    config = load_config(target / "configs/e4.json")
    assert Path(config["normalization"]) == target / "assets/normalization.json"
    assert (
        Path(load_data_config(config["cache_config"])["data"]["cache"])
        == target / "data/e4"
    )
    statistics = load_statistics(config)
    assert statistics["latent_std"].shape == (10496,)
    assert all(torch.isfinite(value).all() for value in statistics.values())
    assert (statistics["latent_std"] > 0).all()


def test_five_future_phrases_and_history_never_cross_a_gap():
    bars = np.r_[np.arange(7) * 8, 80 + np.arange(6) * 8]
    controls = np.zeros((len(bars), 4, 8), np.float32)
    rows = list(
        window_records("TrackA.npz", bars, controls, "train", "codec", "extract")
    )
    assert [row["target_index"] for row in rows] == [0, 1, 2, 7, 8]
    assert [row["target_index"] for row in rows if not row["real_prefix"]] == [0, 7]
    for row in rows:
        target = row["target_index"]
        history = [i for i in row["history_indices"] if i >= 0]
        assert all(i < target for i in history)
        assert np.all(np.diff(bars[target : target + 5]) == 8)
        assert not history or np.all(np.diff(bars[history + [target]]) == 8)


def make_cache(root, overlap=False):
    write_json(
        root / "manifest.json", dict(codec_sha256="codec", extract_sha256="extract")
    )
    complete = {}
    for split, song in (
        ("train", "TrackA"),
        ("validation", "TrackA" if overlap else "TrackB"),
    ):
        folder = root / split
        folder.mkdir()
        bars = np.arange(6) * 8
        z = np.arange(6, dtype=np.float32)[:, None, None] * np.ones(
            (6, 4, 10496), np.float32
        )
        u = np.zeros((6, 4, 8), np.float32)
        np.savez(folder / (song + ".npz"), latents=z, controls=u, start_bars=bars)
        write_json(
            folder / "index.json", [dict(song=song, file=song + ".npz", phrases=6)]
        )
        rows = list(window_records(song + ".npz", bars, u, split, "codec", "extract"))
        (folder / "windows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        complete[split] = dict(
            index_sha256=file_sha256(folder / "index.json"),
            windows_sha256=file_sha256(folder / "windows.jsonl"),
        )
        if split == "validation":
            write_json(
                root / "validation_ids.json",
                [row["sample_id"] for row in rows if row["real_prefix"]],
            )
    write_json(root / "complete.json", complete)
    return dict(
        data=dict(
            cache=str(root),
            validation_ids=str(root / "validation_ids.json"),
            training_windows=2,
            validation_windows=1,
            validation_songs=1,
        )
    )


def test_song_leakage_is_rejected(tmp_path):
    config = make_cache(tmp_path, overlap=True)
    with pytest.raises(ValueError, match="songs overlap"):
        frozen_datasets(config)


def test_training_manifest_rejects_changed_window_order(tmp_path):
    config = make_cache(tmp_path)
    path = tmp_path / "training_ids.json"
    config["data"]["training_ids"] = str(path)
    write_json(path, ["TrackA.npz:8", "TrackA.npz:0"])
    with pytest.raises(ValueError, match="Training ordered window IDs"):
        frozen_datasets(config)


def test_coverage_rejects_a_short_or_duplicate_training_batch(tmp_path):
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/e4.json").read_text())
    cache = tmp_path / "cache"
    data_config = make_cache(cache)
    write_json(tmp_path / "data.json", data_config)
    config.update(cache_config="data.json")
    config["training"].update(updates=1, effective_batch=2)
    write_json(tmp_path / "config.json", config)
    train = tmp_path / "train"
    train.mkdir()
    (train / "final.pt").write_bytes(b"checkpoint identity fixture")
    ids = ["TrackA.npz:0", "TrackA.npz:8"]
    write_json(
        train / "completion.json",
        dict(
            status="completed",
            updates=1,
            data_order_sha256=hashlib.sha256(
                "".join(i + "\n" for i in ids).encode()
            ).hexdigest(),
        ),
    )
    (train / "training.jsonl").write_text(
        json.dumps(dict(step=1, sample_ids=ids)) + "\n"
    )
    assert coverage(tmp_path / "config.json", train)["total_draws"] == 2
    for invalid in [ids[:1], [ids[0], ids[0]]]:
        (train / "training.jsonl").write_text(
            json.dumps(dict(step=1, sample_ids=invalid)) + "\n"
        )
        with pytest.raises(ValueError, match="distinct window batch"):
            coverage(tmp_path / "config.json", train)


def test_inference_prefix_is_independent_of_future_latents(tmp_path):
    config = make_cache(tmp_path)
    train, validation, indices = frozen_datasets(config)
    assert len(train) == 2 and len(indices) == 1
    before = cache_prefix(tmp_path, "validation", "TrackB.npz:8")
    shard = tmp_path / "validation/TrackB.npz"
    with np.load(shard) as archive:
        data = {k: archive[k].copy() for k in archive.files}
    data["latents"][1:] = 999
    data["controls"][1:] = 999
    np.savez(shard, **data)
    after = cache_prefix(tmp_path, "validation", "TrackB.npz:8")
    assert np.array_equal(before[0], after[0])
    assert np.array_equal(before[1], after[1])


def test_codec_checkpoint_relocation_and_wrong_codec_rejection(tmp_path):
    torch.set_num_threads(2)
    codec_config = dict(
        global_dim=8,
        track_dim=1,
        local_tokens=1,
        local_dim=2,
        hidden=8,
        decoder_type="token",
        decoder_width=8,
        decoder_depth=1,
        decoder_heads=2,
    )
    codec = HierarchicalMusicCodec(**codec_config)
    codec_path = tmp_path / "codec.pt"
    torch.save(
        dict(
            format="mwm-v4-hierarchical-codec",
            config=codec_config,
            model=codec.state_dict(),
        ),
        codec_path,
    )
    model = RestoredE4World(
        RestoredConfig(
            latent_dim=26,
            slow_dim=8,
            planner_width=16,
            planner_depth=1,
            planner_heads=4,
            executor_width=16,
            executor_depth=1,
            executor_heads=4,
            global_branch_dim=8,
            adapter_hidden_dim=16,
        )
    )
    checkpoint = tmp_path / "model.pt"
    save_restored(checkpoint, model, codec_checkpoint=codec_path)
    moved = tmp_path / "relocated"
    moved.mkdir()
    relocated_codec = moved / "codec.pt"
    codec_path.rename(relocated_codec)
    loaded, _ = load_restored(
        checkpoint, with_codec=True, codec_checkpoint=relocated_codec
    )
    assert loaded.codec.latent_dim == 26
    assert all(not parameter.requires_grad for parameter in loaded.codec.parameters())
    relocated_codec.write_bytes(b"wrong codec")
    with pytest.raises(ValueError, match="hash is missing or changed"):
        load_restored(checkpoint, with_codec=True, codec_checkpoint=relocated_codec)
