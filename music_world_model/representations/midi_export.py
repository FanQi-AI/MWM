"""Export symbolic grid to playable MIDI with tempo, velocity and retriggers."""

from pathlib import Path
import mido
import numpy as np
from .schema import CANONICAL_TRACKS


def export_midi(segments, controls, path, threshold=0.5):
    """segments [N,6,32,128,3], controls [N,8]; each member spans two bars.

    Sustain joins across member boundaries; a new onset retriggers a note.
    Canonical roles cannot recover the original GM programs: fixed programs
    are an explicit rendering choice, not a learned timbre prediction.
    """
    segments, controls = np.asarray(segments), np.asarray(controls)
    if (
        segments.ndim != 5
        or segments.shape[1:] != (6, 32, 128, 3)
        or controls.shape != (len(segments), 8)
    ):
        raise ValueError("Expected segments [N,6,32,128,3] and controls [N,8]")
    if (
        not 0 < threshold < 1
        or not np.isfinite(segments).all()
        or not np.isfinite(controls).all()
    ):
        raise ValueError("Finite symbols/controls and threshold in (0,1) required")
    midi = mido.MidiFile(ticks_per_beat=480)
    tempo = mido.MidiTrack()
    midi.tracks.append(tempo)
    tempo.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    prev_tick = 0
    for member, control in enumerate(controls):
        tick = member * 32 * 120
        bpm = float(np.clip(control[0] * 240, 30, 300))
        tempo.append(
            mido.MetaMessage(
                "set_tempo", tempo=mido.bpm2tempo(bpm), time=tick - prev_tick
            )
        )
        prev_tick = tick
    grid = segments.transpose(1, 0, 2, 3, 4).reshape(6, -1, 128, 3)
    counts = {}
    for role, name in enumerate(CANONICAL_TRACKS):
        track = mido.MidiTrack()
        midi.tracks.append(track)
        channel = 9 if role == 3 else role
        track.append(mido.MetaMessage("track_name", name=name))
        track.append(
            mido.Message(
                "program_change", channel=channel, program=[0, 32, 0, 0, 24, 48][role]
            )
        )
        events, count = [], 0
        sounding_pitches = np.flatnonzero(
            (grid[role, ..., :2] >= threshold).any(axis=(0, 2))
        )
        for pitch in sounding_pitches:
            pitch = int(pitch)
            onset = grid[role, :, pitch, 0] >= threshold
            active = onset | (grid[role, :, pitch, 1] >= threshold)
            starts = np.flatnonzero(active & (~np.r_[False, active[:-1]] | onset))
            ends = np.flatnonzero(np.r_[False, active] & np.r_[~active | onset, True])
            if len(starts) != len(ends):
                raise AssertionError("Unbalanced MIDI note spans")
            for start, end in zip(starts, ends):
                velocity = int(
                    np.clip(round(float(grid[role, start, pitch, 2]) * 127), 1, 127)
                )
                events.append((int(start) * 120, 1, pitch, velocity))
                events.append((int(end) * 120, 0, pitch, 0))
            count += len(starts)
        prev_tick = 0
        for tick, on, pitch, velocity in sorted(events):
            track.append(
                mido.Message(
                    "note_on" if on else "note_off",
                    note=pitch,
                    velocity=velocity,
                    channel=channel,
                    time=tick - prev_tick,
                )
            )
            prev_tick = tick
        counts[name] = count
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    midi.save(str(path))
    return counts


def render_preview(midi_path, wav_path, sample_rate=22050):
    """Simple synthesizer for debugging; not a learned audio decoder."""
    import pretty_midi
    import soundfile as sf

    midi = pretty_midi.PrettyMIDI(str(midi_path))
    waveform = midi.synthesize(fs=sample_rate).astype(np.float32)
    rng = np.random.default_rng(7)
    for instrument in midi.instruments:
        if not instrument.is_drum:
            continue
        for note in instrument.notes:
            start = int(note.start * sample_rate)
            n = min(int(0.12 * sample_rate), len(waveform) - start)
            if n > 0:
                t = np.arange(n) / sample_rate
                sound = (
                    np.sin(2 * np.pi * 65 * t)
                    if note.pitch in [35, 36]
                    else rng.standard_normal(n)
                )
                waveform[start : start + n] += (
                    0.15 * note.velocity / 127 * sound * np.exp(-t * 35)
                ).astype(np.float32)
    waveform /= max(1.0, float(np.max(np.abs(waveform), initial=0)))
    sf.write(wav_path, waveform, sample_rate)
