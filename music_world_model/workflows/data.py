"""Portable frozen window manifests; train/development/test remain distinct."""
from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def phrase_windows(index, horizon, context=6):
    by_song = {}
    for row in index:
        by_song.setdefault(row['song_id'], set()).add(int(row['phrase_start_bar']))
    rows = []
    for song, bars in sorted(by_song.items()):
        for start in sorted(bars):
            sequence = [start+8*i for i in range(context+horizon)]
            if set(sequence) <= bars:
                target = sequence[context]
                rows.append(dict(sample_id=f'{song}::{target}', song_id=song, split='test',
                                 shard=f'{song}.npz', context_bars=sequence[:context],
                                 target_bars=sequence[context:]))
    return rows


class WindowDataset:
    def __init__(self, root, manifest, *, expected_split=None, codec_sha256=None):
        self.root = Path(root)
        self.manifest = read_json(manifest) if isinstance(manifest, (str, Path)) else manifest
        self.rows = self.manifest['windows']
        self.split = self.manifest['split']
        if expected_split and self.split != expected_split:
            raise ValueError(f'Expected {expected_split} data, found {self.split}')
        if not self.rows or len({r['sample_id'] for r in self.rows}) != len(self.rows):
            raise ValueError('Window IDs must be nonempty and unique')
        songs = {r['song_id'] for r in self.rows}
        if self.manifest.get('song_count', len(songs)) != len(songs):
            raise ValueError('Frozen song count changed')
        if self.manifest.get('window_count', len(self.rows)) != len(self.rows):
            raise ValueError('Frozen window count changed')
        self.metadata = read_json(self.root/'manifest.json')
        if codec_sha256 and self.metadata.get('codec_sha256') != codec_sha256:
            raise ValueError('Cache and model use different codec coordinates')
        self.cache = OrderedDict()

    def __len__(self):
        return len(self.rows)

    def arrays(self, name):
        if name not in self.cache:
            with np.load(self.root/self.split/name, allow_pickle=False) as data:
                arrays = {k: data[k] for k in data.files}
            z, u, bars = (arrays[k] for k in ('latents', 'controls', 'start_bars'))
            if z.ndim != 3 or z.shape[1] != 4 or u.shape != (*z.shape[:2], 8):
                raise ValueError('Cache requires [phrases,4,D] latents and [phrases,4,8] controls')
            if len(set(bars.tolist())) != len(bars) or len(bars) != len(z):
                raise ValueError('Phrase starts must be unique and aligned')
            if not np.isfinite(z).all() or not np.isfinite(u).all():
                raise ValueError('Nonfinite cache tensors')
            self.cache[name] = arrays
            if len(self.cache) > 2:
                self.cache.popitem(last=False)
        self.cache.move_to_end(name)
        return self.cache[name]

    def batch(self, indices, *, horizon, device='cpu', decoded=False, context=6):
        result = {k: [] for k in ('context_latents', 'context_controls', 'future_latents', 'future_controls')}
        grids = []
        for i in indices:
            row = self.rows[int(i)]
            if row.get('split', self.split) != self.split:
                raise ValueError('Window split mismatch')
            d = self.arrays(row['shard'])
            bars = d['start_bars'].tolist()
            if 'context_bars' in row:
                past = [bars.index(b) for b in row['context_bars']]
                future = [bars.index(b) for b in row['target_bars'][:horizon]]
                if len(past) < context and self.manifest.get('prefix_padding') == 'left_zero':
                    past = [-1]*(context-len(past)) + past
            else:
                past = row['history_indices'][-context:]
                future = list(range(row['target_index'], row['target_index']+horizon))
            if len(past) != context or len(future) != horizon or max(future) >= len(bars):
                raise ValueError('Incomplete requested prefix or horizon')
            sequence = [bars[j] for j in past+future if j >= 0]
            if any(b-a != 8 for a, b in zip(sequence, sequence[1:])):
                raise ValueError('Window crosses a temporal discontinuity')
            for key, name in [('latents', 'latents'), ('controls', 'controls')]:
                result['context_'+key].append(np.stack([d[name][j] if j >= 0 else np.zeros_like(d[name][0]) for j in past]))
                result['future_'+key].append(d[name][future])
            if decoded:
                value = d['segments'][future].astype(np.float32)
                if d['segments'].dtype == np.uint8:
                    value /= 127.
                if value.shape[1:] != (4,6,32,128,3) or value.min() < 0 or value.max() > 1:
                    raise ValueError('Expected normalized canonical segment grids')
                grids.append(value)
        out = {k: torch.from_numpy(np.stack(v).astype(np.float32)).to(device) for k,v in result.items()}
        if decoded:
            out['grids'] = np.stack(grids)
        return out
