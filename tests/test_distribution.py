"""Validate the public distribution's names, contents, and integrity manifest."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def test_source_distribution_has_no_weights():
    files = json.loads((ROOT/'RELEASE_MANIFEST.json').read_text())
    assert files['weights_included'] is False
    assert not any(Path(name).suffix in {'.pt', '.pth', '.ckpt', '.safetensors'}
                   for name in files['files'])
    for name, expected in files['files'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected


def test_public_names_use_functional_identifiers():
    files = json.loads((ROOT/'RELEASE_MANIFEST.json').read_text())['files']
    iteration = re.compile(r'(?i)(?<![a-z0-9])[v][0-9]+(?:\.[0-9]+)*(?![a-z0-9])')
    for name in files:
        assert iteration.search(name) is None, name
        assert Path(name).parts[0] in {
            'music_world_model', 'evaluation', 'tests', 'configs', 'manifests',
            'examples', 'README.md', 'pyproject.toml'}


def test_external_codec_is_loaded_from_architecture_metadata(tmp_path):
    import torch
    from music_world_model.checkpoint import load_symbolic_codec
    from music_world_model.models.hierarchical_codec import HierarchicalMusicCodec
    config = dict(global_dim=8, track_dim=2, local_tokens=2, local_dim=2,
                  hidden=8, decoder_type='flat')
    source = HierarchicalMusicCodec(**config)
    path = tmp_path/'codec.pt'
    torch.save(dict(format='symbolic-music', config=config, model=source.state_dict()), path)
    loaded, _ = load_symbolic_codec(path)
    assert loaded.latent_dim == 44
    for name, value in source.state_dict().items():
        assert torch.equal(loaded.codec.state_dict()[name], value)
