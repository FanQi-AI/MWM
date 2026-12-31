import json
import os
from dataclasses import asdict
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import numpy as np
import pretty_midi
import yaml

from .quantize import midi_grid_positions, quantize_absolute_span
from .schema import CANONICAL_TRACKS, SEGMENT_STEPS, SegmentExample, SegmentSpec


def iter_slakh2100_tracks(
    root: str, splits: Iterable[str]
) -> Iterator[Tuple[str, str, str]]:
    for split in splits:
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            continue
        for name in sorted(os.listdir(split_dir)):
            track_dir = os.path.join(split_dir, name)
            if os.path.isdir(track_dir):
                yield split, name, track_dir


def load_yaml(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _read_stem_notes(stem_midi_path: str) -> List[pretty_midi.Note]:
    midi = pretty_midi.PrettyMIDI(stem_midi_path)
    notes: List[pretty_midi.Note] = []
    for instrument in midi.instruments:
        notes.extend(instrument.notes)
    return notes


def _estimate_track_role(stem_meta: Dict, notes: List[pretty_midi.Note]) -> str:
    if stem_meta.get("is_drum", False):
        return "drums"

    inst_class = str(stem_meta.get("inst_class", "")).lower()
    if "bass" in inst_class:
        return "bass"

    if not notes:
        return "other"

    avg_pitch = sum(note.pitch for note in notes) / len(notes)
    onset_times = sorted(note.start for note in notes)
    unique_starts = len(set(round(t, 3) for t in onset_times))
    monophony_ratio = unique_starts / max(1, len(notes))

    if monophony_ratio > 0.85 and avg_pitch >= 60:
        return "melody"
    if monophony_ratio < 0.55:
        return "chords"
    if any(
        token in inst_class
        for token in ("piano", "guitar", "organ", "strings", "synth", "brass", "wind")
    ):
        return "accompaniment"
    return "other"


def _local_tempo_bpm(midi: pretty_midi.PrettyMIDI, segment_start: float) -> float:
    times, tempi = midi.get_tempo_changes()
    if len(tempi) == 0:
        return 120.0
    idx = int(np.searchsorted(times, segment_start, side="right") - 1)
    idx = max(0, min(idx, len(tempi) - 1))
    return float(tempi[idx])


def _segment_has_supported_time_signature(
    midi: pretty_midi.PrettyMIDI,
    segment_start: float,
    segment_end: float,
    spec: SegmentSpec,
) -> bool:
    if not spec.require_four_four:
        return True

    current_num, current_den = 4, 4
    for ts in sorted(midi.time_signature_changes, key=lambda item: item.time):
        if ts.time <= segment_start:
            current_num, current_den = ts.numerator, ts.denominator
            continue
        if ts.time < segment_end:
            return False
        break
    return current_num == 4 and current_den == 4


def _segment_boundaries(midi: pretty_midi.PrettyMIDI) -> List[float]:
    downbeats = list(midi.get_downbeats())
    if len(downbeats) >= 3:
        return downbeats
    beat_starts = list(midi.get_beats())
    if len(beat_starts) < 8:
        return []
    return [beat_starts[i] for i in range(0, len(beat_starts), 4)]


def _stem_note_map(track_dir: str, metadata: Dict) -> Dict[str, List[pretty_midi.Note]]:
    stem_dir = os.path.join(track_dir, "MIDI")
    out: Dict[str, List[pretty_midi.Note]] = {}
    stems = metadata.get("stems", {})
    for stem_id, stem_meta in stems.items():
        if not stem_meta.get("midi_saved", False):
            continue
        stem_path = os.path.join(stem_dir, f"{stem_id}.mid")
        if not os.path.isfile(stem_path):
            continue
        try:
            out[stem_id] = _read_stem_notes(stem_path)
        except Exception:
            continue
    return out


def _empty_segment_tensor(spec: SegmentSpec) -> np.ndarray:
    return np.zeros(
        (spec.n_tracks, spec.segment_steps, spec.feature_dim, spec.n_channels),
        dtype=np.float32,
    )


def extract_source_controls(
    track_dir: str, spec: Optional[SegmentSpec] = None
) -> Dict[int, np.ndarray]:
    """Descriptors and eligibility from source-time note intersections.

    A note can intersect a segment in seconds while its quantized span ends
    at the segment boundary. Controls intentionally describe source notes,
    independently of the canonical grid used as codec input.
    """
    spec = spec or SegmentSpec()
    midi_path = os.path.join(track_dir, "all_src.mid")
    metadata_path = os.path.join(track_dir, "metadata.yaml")
    if not os.path.isfile(midi_path) or not os.path.isfile(metadata_path):
        return {}
    try:
        midi = pretty_midi.PrettyMIDI(midi_path)
    except Exception:
        return {}
    metadata = load_yaml(metadata_path)
    downbeats = _segment_boundaries(midi)
    stems = []
    for stem_id, notes in _stem_note_map(track_dir, metadata).items():
        role = _estimate_track_role(metadata.get("stems", {}).get(stem_id, {}), notes)
        valid = [note for note in notes if 0 <= note.pitch < spec.feature_dim]
        stems.append(
            (
                spec.canonical_tracks.index(role),
                np.array([note.start for note in valid]),
                np.array([note.end for note in valid]),
            )
        )
    controls = {}
    for bar in range(len(downbeats) - spec.bars_per_segment):
        start, end = float(downbeats[bar]), float(
            downbeats[bar + spec.bars_per_segment]
        )
        if end <= start or not _segment_has_supported_time_signature(
            midi, start, end, spec
        ):
            continue
        count, roles = 0, [0] * spec.n_tracks
        for role, starts, ends in stems:
            n = int(np.count_nonzero((ends > start) & (starts < end)))
            count += n
            if n:
                roles[role] = 1
        if count:
            controls[bar] = np.array(
                [
                    _local_tempo_bpm(midi, start) / 240.0,
                    count / spec.segment_steps,
                    *roles,
                ],
                dtype=np.float32,
            )
    return controls


def extract_slakh2100_track(
    track_dir: str, split: str, spec: Optional[SegmentSpec] = None, start_bars=None
) -> List[SegmentExample]:
    spec = spec or SegmentSpec()
    all_src_path = os.path.join(track_dir, "all_src.mid")
    metadata_path = os.path.join(track_dir, "metadata.yaml")
    song_id = os.path.basename(track_dir)

    if not os.path.isfile(all_src_path) or not os.path.isfile(metadata_path):
        return []

    try:
        midi = pretty_midi.PrettyMIDI(all_src_path)
    except Exception:
        return []
    metadata = load_yaml(metadata_path)
    downbeats = _segment_boundaries(midi)
    if len(downbeats) < spec.bars_per_segment + 1:
        return []

    stem_notes = _stem_note_map(track_dir, metadata)
    stem_roles: Dict[str, str] = {}
    for stem_id, notes in stem_notes.items():
        stem_roles[stem_id] = _estimate_track_role(
            metadata.get("stems", {}).get(stem_id, {}), notes
        )

    # Quantize once in beat time, before clipping into segments. Requantizing
    # clipped seconds can shift grid-aligned events and invent short carry notes.
    spans = {}
    for stem_id, notes in stem_notes.items():
        positions = midi_grid_positions(
            midi, [(n.start, n.end) for n in notes], spec.steps_per_bar / 4
        )
        spans[stem_id] = [
            (n, *quantize_absolute_span(*p)) for n, p in zip(notes, positions)
        ]
    boundary_grid = midi_grid_positions(midi, downbeats, spec.steps_per_bar / 4)

    examples: List[SegmentExample] = []
    candidates = (
        range(0, len(downbeats) - spec.bars_per_segment)
        if start_bars is None
        else sorted(set(start_bars))
    )
    for start_bar in candidates:
        if start_bar < 0 or start_bar + spec.bars_per_segment >= len(downbeats):
            raise ValueError(f"Invalid requested start bar: {start_bar}")
        start_time = float(downbeats[start_bar])
        end_time = float(downbeats[start_bar + spec.bars_per_segment])
        if end_time <= start_time:
            continue
        if not _segment_has_supported_time_signature(midi, start_time, end_time, spec):
            continue

        tensor = _empty_segment_tensor(spec)
        grid_start = int(np.floor(boundary_grid[start_bar] + 1e-7))
        grid_end = grid_start + spec.segment_steps
        note_count = 0
        for stem_id, notes in spans.items():
            role = stem_roles.get(stem_id, "other")
            track_idx = spec.canonical_tracks.index(role)
            for note, onset, offset in notes:
                if note.pitch < 0 or note.pitch >= spec.feature_dim:
                    continue
                if offset <= grid_start or onset >= grid_end:
                    continue
                step_start, step_end = max(0, onset - grid_start), min(
                    spec.segment_steps, offset - grid_start
                )
                velocity = float(note.velocity) / 127.0
                # A note that began in the previous segment is a continuation.
                # Export joins sustain across segments; a synthetic onset here
                # would instead split/retrigger the note every two bars.
                sustain_start = step_start
                if onset >= grid_start:
                    tensor[track_idx, step_start, note.pitch, 0] = 1.0
                    sustain_start += 1
                tensor[track_idx, sustain_start:step_end, note.pitch, 1] = 1.0
                tensor[track_idx, step_start:step_end, note.pitch, 2] = np.maximum(
                    tensor[track_idx, step_start:step_end, note.pitch, 2],
                    velocity,
                )
                note_count += 1

        instrumentation_mask = tuple(
            int(tensor[i].sum() > 0) for i in range(spec.n_tracks)
        )
        if sum(instrumentation_mask) == 0:
            continue

        tempo = _local_tempo_bpm(midi, start_time)
        note_density = float(note_count) / float(spec.segment_steps)
        segment_id = f"{song_id}_bar{start_bar:04d}"
        examples.append(
            SegmentExample(
                segment_id=segment_id,
                song_id=song_id,
                source_path=all_src_path,
                split=split,
                start_bar=start_bar,
                n_bars=spec.bars_per_segment,
                start_time=start_time,
                end_time=end_time,
                tempo=tempo,
                note_density=note_density,
                instrumentation_mask=instrumentation_mask,
                track_names=spec.canonical_tracks,
                segment_tensor=tensor,
            )
        )
    return examples


def save_segment_example(example: SegmentExample, output_path: str) -> None:
    payload = example.metadata()
    payload["instrumentation_mask"] = list(payload["instrumentation_mask"])
    payload["track_names"] = list(payload["track_names"])
    payload["segment_tensor"] = example.segment_tensor
    with open(output_path, "wb") as handle:
        np.save(handle, payload, allow_pickle=True)


def format_index_record(example: SegmentExample, relative_path: str) -> str:
    payload = example.metadata()
    payload["instrumentation_mask"] = list(payload["instrumentation_mask"])
    payload["track_names"] = list(payload["track_names"])
    payload["relative_path"] = relative_path
    return json.dumps(payload, ensure_ascii=True)
