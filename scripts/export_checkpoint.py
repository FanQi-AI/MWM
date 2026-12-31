"""Export final E4 weights with portable metadata and tensor identity checks."""

import argparse
import hashlib
from pathlib import Path
import shutil
import torch
from music_world_model.config import load_config
from music_world_model.data import file_sha256, write_json


def tensor_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e4.json")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--codec-checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    if file_sha256(args.codec_checkpoint) != config["codec_sha256"]:
        raise ValueError("Wrong frozen E4 codec")
    saved = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    if (
        saved.get("format") != "mwm-e4-restored-e3-residual-v1"
        or saved["config"] != config["model"]
    ):
        raise ValueError(
            "Checkpoint architecture differs from the public configuration"
        )
    if saved.get("extra", {}).get("step") != config["training"]["updates"]:
        raise ValueError("Expected the fixed final-update checkpoint")
    if saved.get("codec_sha256") != config["codec_sha256"]:
        raise ValueError("Predictor and codec identities differ")
    args.output.mkdir(parents=True, exist_ok=False)
    folder = args.output / "checkpoints"
    folder.mkdir()
    source_hash = file_sha256(args.checkpoint)
    state_hash = tensor_sha256(saved["world"])
    public = dict(
        format=saved["format"],
        config=saved["config"],
        world=saved["world"],
        codec_checkpoint="codec.pt",
        codec_sha256=config["codec_sha256"],
        optimizer=None,
        artifact_scope="metric_tuning",
        extra=dict(
            step=config["training"]["updates"],
            artifact_scope="metric_tuning",
            training=config["training"],
            source_checkpoint_sha256=source_hash,
        ),
    )
    torch.save(public, folder / "predictor.pt")
    shutil.copyfile(args.codec_checkpoint, folder / "codec.pt")
    reloaded = torch.load(
        folder / "predictor.pt", map_location="cpu", weights_only=False, mmap=True
    )
    if tensor_sha256(reloaded["world"]) != state_hash:
        raise ValueError("Export changed predictor tensors")
    scope = dict(
        artifact_scope="metric_tuning",
        is_original_model=False,
        eligible_as_default_model=False,
        scope_applies_to_descendants=True,
        predictor_initialization="random",
        base_predictor_checkpoint=None,
        source_checkpoint_sha256=source_hash,
        frozen_codec_sha256=config["codec_sha256"],
        parameters=config["training"],
    )
    write_json(folder / "MODEL_SCOPE.json", scope)
    files = {
        name: dict(
            sha256=file_sha256(folder / name), bytes=(folder / name).stat().st_size
        )
        for name in ("codec.pt", "predictor.pt")
    }
    manifest = dict(
        format="e4-public-weights-v1",
        artifact_scope="metric_tuning",
        training_checkpoint_sha256=source_hash,
        predictor_tensor_sha256=state_hash,
        tensor_export_verification="passed",
        checkpoint_update=config["training"]["updates"],
        config=config["model"],
        files=files,
    )
    write_json(args.output / "checkpoints.json", manifest)
    (args.output / "SHA256SUMS").write_text(
        "".join(
            f'{info["sha256"]}  checkpoints/{name}\n' for name, info in files.items()
        )
    )
    print(args.output)


if __name__ == "__main__":
    main()
