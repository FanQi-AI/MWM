"""Build the frozen training cache from a local Slakh source library."""
import os
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import pretty_midi
from music_world_model.representations.extract import (
    load_yaml, _segment_boundaries, _stem_note_map, _estimate_track_role,
    _segment_has_supported_time_signature, _local_tempo_bpm, extract_slakh2100_track)
from music_world_model.representations.schema import SegmentSpec
from music_world_model.checkpoint import load_symbolic_codec
from .data import read_json, write_json, sha256, WindowDataset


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



def prepare_train(args):
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise ValueError('Choose an empty output directory')
    (out/'train').mkdir(parents=True,exist_ok=True)
    manifest=read_json(args.manifest)
    if manifest['split']!='train':raise ValueError('Expected the frozen training manifest')
    codec,_=load_symbolic_codec(args.codec)
    codec.to(args.device).eval().requires_grad_(False)
    songs=sorted({r['song_id'] for r in manifest['windows']})
    for song in songs:
        data=encode_song(Path(args.input_root)/'train'/song,'train',codec,args.device,args.batch_size)
        if data is None:raise ValueError(f'No eligible phrases for {song}')
        np.savez_compressed(out/'train'/f'{song}.npz',**data)
        print(song,flush=True)
    write_json(out/'manifest.json',dict(schema='music-world-model-cache',split='train',
               codec_sha256=sha256(args.codec),window_manifest_sha256=sha256(args.manifest)))
    dataset=WindowDataset(out,args.manifest,expected_split='train')
    for i in range(len(dataset)):dataset.batch([i],horizon=4)


@torch.inference_mode()
def prepare_test_midi(args):
    out=Path(args.output)
    if out.exists() and any(out.iterdir()):raise ValueError('Choose an empty output directory')
    (out/'test').mkdir(parents=True,exist_ok=True)
    index=read_json(args.index)
    if index['split']!='test':raise ValueError('Expected the fixed test phrase index')
    codec,_=load_symbolic_codec(args.codec)
    codec.to(args.device).eval().requires_grad_(False)
    groups={}
    for row in index['phrases']:groups.setdefault(row['song_id'],[]).append(row)
    for song,rows in sorted(groups.items()):
        track=Path(args.input_root)/'test'/song
        starts=sorted({bar for row in rows for bar in row['segment_start_bars']})
        examples={x.start_bar:x for x in extract_slakh2100_track(str(track),'test',start_bars=starts)}
        source_controls=extract_source_controls(str(track),SegmentSpec())
        missing=set(starts)-set(source_controls)
        if missing:raise ValueError(f'{song}: source segments absent at {sorted(missing)}')
        grids={bar:examples[bar].segment_tensor if bar in examples else np.zeros((6,32,128,3),np.float32)
               for bar in starts}
        latents={}
        for start in range(0,len(starts),args.batch_size):
            chosen=starts[start:start+args.batch_size]
            x=torch.from_numpy(np.stack([grids[b] for b in chosen]).astype(np.float32)).to(args.device)
            z=codec.encoder(x)['latent'].cpu().numpy()
            latents.update(zip(chosen,z,strict=True))
        rows=sorted(rows,key=lambda x:x['phrase_start_bar'])
        pack=lambda source:np.stack([np.stack([source[b] for b in r['segment_start_bars']]) for r in rows])
        np.savez_compressed(out/'test'/f'{song}.npz',latents=pack(latents),controls=pack(source_controls),
                            segments=pack(grids),start_bars=np.array([r['phrase_start_bar'] for r in rows]))
        print(song,flush=True)
    write_json(out/'manifest.json',dict(schema='music-world-model-cache',split='test',
        codec_sha256=sha256(args.codec),phrase_index_sha256=sha256(args.index),songs=len(groups),phrases=len(index['phrases'])))
