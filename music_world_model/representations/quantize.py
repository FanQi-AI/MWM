from typing import Optional, Tuple
import numpy as np


def midi_grid_positions(midi, times, steps_per_beat=4):
    """Integrate the tempo map without rounding to the source MIDI tick size."""
    tempo_times, bpms = midi.get_tempo_changes()
    origins = np.r_[
        0.0, np.cumsum(np.diff(tempo_times) * bpms[:-1] / 60 * steps_per_beat)
    ]
    times = np.asarray(times, dtype=np.float64)
    indices = np.maximum(0, np.searchsorted(tempo_times, times, side="right") - 1)
    return (
        origins[indices]
        + (times - tempo_times[indices]) * bpms[indices] / 60 * steps_per_beat
    )


def quantize_absolute_span(start, end):
    """Floor once on the song grid, with a tolerance for floating point integers."""
    onset = int(np.floor(start + 1e-7))
    return onset, max(onset + 1, int(np.floor(end + 1e-7)))


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def quantize_note_to_step_span(
    note_start: float,
    note_end: float,
    segment_start: float,
    segment_end: float,
    n_steps: int,
) -> Optional[Tuple[int, int]]:
    if note_end <= segment_start or note_start >= segment_end:
        return None

    duration = segment_end - segment_start
    if duration <= 0:
        return None

    clipped_start = max(note_start, segment_start)
    clipped_end = min(note_end, segment_end)

    rel_start = (clipped_start - segment_start) / duration
    rel_end = (clipped_end - segment_start) / duration

    start_idx = clamp(int(np.floor(rel_start * n_steps + 1e-7)), 0, n_steps - 1)
    end_idx = clamp(int(np.floor(rel_end * n_steps + 1e-7)), 0, n_steps)
    if end_idx <= start_idx:
        end_idx = min(n_steps, start_idx + 1)
    return start_idx, end_idx
