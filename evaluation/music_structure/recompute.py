"""Portable, isolated scoring of an explicit manifest of saved outputs.

Run: python recompute.py --manifest manifest.json --output new_result_directory
Requires numpy, plus miditoolkit for MIDI inputs. No model inference or training.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np

try:
    from .metrics import PROTOCOL, score_window, validate_features
except ImportError:  # Standalone extracted ZIP.
    from metrics import PROTOCOL, score_window, validate_features

PRIMARY = ("gc_kappa", "sc_diversity", "pitch_diversity_match")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def load_features(spec, base, bars):
    path = (base / spec["path"]).resolve()
    start = spec.get("start_bar", 0)
    if not isinstance(start, int) or isinstance(start, bool) or start < 0:
        raise ValueError("start_bar must be a nonnegative integer")
    file_hash = digest(path)
    if spec.get("sha256") is not None and spec["sha256"] != file_hash:
        raise ValueError(f"Input hash mismatch: {path}")
    if path.suffix.lower() == ".npz":
        if start:
            raise ValueError("NPZ features must already be cropped; start_bar must be zero")
        with np.load(path, allow_pickle=False) as data:
            g, c = validate_features(data["onsets"], data["pitch_class_counts"])
    elif path.suffix.lower() in {".mid", ".midi"}:
        import miditoolkit
        midi = miditoolkit.MidiFile(str(path))
        ticks_per_bar = 4 * midi.ticks_per_beat
        if ticks_per_bar <= 0:
            raise ValueError("MIDI must use positive PPQN timing")
        begin, end = start * ticks_per_bar, (start + bars) * ticks_per_bar
        if any((t.numerator, t.denominator) != (4, 4)
               for t in midi.time_signature_changes if t.time < end):
            raise ValueError("This protocol supports 4/4 from tick zero through the crop")
        g, c = np.zeros((bars, 16), dtype=bool), np.zeros(12, dtype=np.int64)
        for instrument in midi.instruments:
            for note in instrument.notes:
                if note.end <= note.start or not 0 <= note.pitch < 128 or note.start < 0:
                    raise ValueError("Invalid MIDI note")
                if note.end <= begin or note.start >= end:
                    continue
                if not instrument.is_drum:
                    c[note.pitch % 12] += 1  # Include an intersecting carry-in once.
                if note.start >= begin:
                    step = (int(note.start) - begin) * 16 // ticks_per_bar
                    g[step // 16, step % 16] = True
        g, c = validate_features(g, c)
    else:
        raise ValueError("Use a MIDI file or a cropped feature NPZ")
    if g.shape != (bars, 16):
        raise ValueError(f"Expected {bars} complete bars in {path}")
    feature_hash = hashlib.sha256(g.tobytes() + c.astype('<f8').tobytes()).hexdigest()
    return g, c, {"path": str(path), "sha256": file_hash,
                  "start_bar": start, "feature_sha256": feature_hash}


def validate_manifest(manifest):
    if manifest.get("schema") != PROTOCOL or manifest.get("bars") != 8:
        raise ValueError(f"Expected schema {PROTOCOL!r} and bars=8")
    models = manifest.get("models", [])
    if (not models or any(not isinstance(x, str) or not x for x in models)
            or len(set(models)) != len(models)):
        raise ValueError("models must be a nonempty unique list of names")
    records = manifest.get("records", [])
    if not records:
        raise ValueError("Manifest has no records")
    seen, keys_by_model = set(), defaultdict(set)
    for row in records:
        if any(not isinstance(row.get(k), str) or not row[k]
               for k in ("model", "cohort", "song_id", "window_id", "seed")):
            raise ValueError("Every record needs string model/cohort/song_id/window_id/seed")
        if row["model"] not in models or row.get("status") not in {"complete", "failed"}:
            raise ValueError("Unknown model or status; use complete or failed")
        key = tuple(row[k] for k in ("cohort", "song_id", "window_id"))
        unique = (row["model"], *key, row["seed"])
        if unique in seen:
            raise ValueError(f"Duplicate sample: {unique}")
        seen.add(unique)
        keys_by_model[row["model"]].add(key)
        if "reference" not in row or (row["status"] == "complete" and "prediction" not in row):
            raise ValueError("Reference is required; complete records also need prediction")
    expected = keys_by_model[models[0]]
    if any(keys_by_model[m] != expected for m in models):
        raise ValueError("All models must list the same windows, including failures")


def aggregate(records, models, resamples, seed):
    """Seeds -> windows -> songs; all compared models share eligible windows.

    If any declared seed failed, exclude that window for every model from
    primary paired means, and report completion/coverage explicitly.
    """
    groups = defaultdict(list)
    for r in records:
        key = tuple(r[k] for k in ("cohort", "song_id", "window_id"))
        groups[(r["model"], key)].append(r)
    cohorts = sorted({r["cohort"] for r in records})
    summary, song_records = [], []
    for cohort in cohorts:
        keys = sorted({key for _, key in groups if key[0] == cohort})
        complete = [key for key in keys if all(
            all(r["status"] == "complete" for r in groups[(m, key)]) for m in models)]
        # Primary metrics use a reference-defined mask. Legacy diagnostics
        # remain sample-level to avoid output-dependent exclusions in ranking.
        for metric in PRIMARY:
            eligible = [key for key in complete if all(
                all(r["metrics"][metric] is not None for r in groups[(m, key)]) for m in models)]
            songs = sorted({key[1] for key in eligible})
            draws = (np.random.default_rng(seed).integers(0, len(songs), (resamples, len(songs)))
                     if songs else None)
            for model in models:
                by_song = defaultdict(list)
                for key in eligible:
                    by_song[key[1]].append(float(np.mean([r["metrics"][metric]
                                                         for r in groups[(model, key)]])))
                values = np.array([np.mean(by_song[s]) for s in songs])
                rows = [r for r in records if r["cohort"] == cohort and r["model"] == model]
                result = {"cohort": cohort, "model": model, "metric": metric,
                          "mean": float(values.mean()) if len(values) else None,
                          "song_sd": float(values.std(ddof=1)) if len(values) > 1 else None,
                          "ci95": np.quantile(values[draws].mean(axis=1), [.025, .975]).tolist() if len(values) > 1 else None,
                          "eligible_songs": len(songs), "eligible_windows": len(eligible),
                          "declared_windows": len(keys), "paired_complete_windows": len(complete),
                          "complete_outputs": sum(r["status"] == "complete" for r in rows),
                          "declared_outputs": len(rows)}
                summary.append(result)
                for song, value in zip(songs, values):
                    song_records.append({"cohort": cohort, "model": model, "metric": metric,
                                         "song_id": song, "mean": float(value),
                                         "windows": len(by_song[song])})
    return summary, song_records


def run(manifest_path, output, resamples=10000, seed=0):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory; existing results are never overwritten")
    if resamples < 1:
        raise ValueError("bootstrap resamples must be positive")
    manifest = json.loads(manifest_path.read_text())
    validate_manifest(manifest)
    records, references, cache = [], {}, {}

    def load(spec):
        key = json.dumps(spec, sort_keys=True)
        if key not in cache:
            cache[key] = load_features(spec, manifest_path.parent, manifest["bars"])
        return cache[key]

    for row in manifest["records"]:
        record = {k: row[k] for k in ("model", "cohort", "song_id", "window_id", "seed", "status")}
        rg, rc, ref = load(row["reference"])
        key = tuple(row[k] for k in ("cohort", "song_id", "window_id"))
        if key in references and references[key] != ref["feature_sha256"]:
            raise ValueError(f"Reference differs between methods or seeds: {key}")
        references[key] = ref["feature_sha256"]
        record["reference"] = ref
        if row["status"] == "complete":
            pg, pc, pred = load(row["prediction"])
            record.update(prediction=pred, metrics=score_window(pg, pc, rg, rc))
        else:
            record["failure_reason"] = row.get("failure_reason", "declared failed")
        records.append(record)
    summary, songs = aggregate(records, manifest["models"], resamples, seed)
    # Detect a source changing during scoring, without touching any input.
    for _, _, source in cache.values():
        if digest(source["path"]) != source["sha256"]:
            raise ValueError(f"Source changed while scoring: {source['path']}")
    output.mkdir(parents=True, exist_ok=False)
    dump(output / "manifest.json", manifest)
    dump(output / "per_sample.json", records)
    dump(output / "per_song.json", songs)
    dump(output / "summary.json", summary)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    if any(Path(source["path"]).suffix.lower() in {".mid", ".midi"}
           for _, _, source in cache.values()):
        versions["miditoolkit"] = version("miditoolkit")
    dump(output / "protocol.json", {
        "schema": PROTOCOL, "status": "complete",
        "manifest_sha256": digest(manifest_path),
        "source_sha256": {p.name: digest(p) for p in Path(__file__).parent.glob('*.py')},
        "versions": versions,
        "bootstrap_resamples": resamples, "bootstrap_seed": seed,
        "aggregation": "all declared seeds complete, common windows; seeds -> windows -> songs equally",
        "pitch_eligibility": "reference has pitched events; silent predictions score zero",
        "units": "raw; GC_kappa in [-1,1], SC_D and diversity match in [0,1]",
        "training_updates": 0, "inference_runs": 0,
    })
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = run(args.manifest, args.output, args.bootstrap, args.seed)
    print(json.dumps({"output": str(args.output.resolve()), "summary_rows": len(summary)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
