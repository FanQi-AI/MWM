"""Generate continuation MIDI from an observed E4 prefix."""

import argparse
from pathlib import Path
import numpy as np
import torch
from music_world_model.data import PhraseDataset, file_sha256, write_json
from music_world_model.world.restored_e4 import load_restored
from music_world_model.representations.midi_export import export_midi


def cache_prefix(cache, split, sample_id, context=6, latent_dim=10496):
    dataset = PhraseDataset(cache, split)
    matches = [row for row in dataset.windows if row["sample_id"] == sample_id]
    if len(matches) != 1:
        raise ValueError("Sample ID must identify exactly one prepared window")
    row = matches[0]
    data = dataset._load(row["shard"])
    z = np.zeros((1, context, 4, latent_dim), np.float32)
    u = np.zeros((1, context, 4, 8), np.float32)
    history = row["history_indices"][-context:]
    if len(history) != context or any(i >= row["target_index"] for i in history):
        raise ValueError("Invalid observed prefix")
    for slot, index in enumerate(history):
        if index >= 0:
            z[0, slot], u[0, slot] = data["latents"][index], data["controls"][index]
    return z, u, dataset.manifest["codec_sha256"]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--codec-checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument(
        "--prefix",
        type=Path,
        help="NPZ with latents [1,6,4,10496], controls [1,6,4,8], codec_sha256 scalar",
    )
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--sample-id", help="Required with --cache")
    parser.add_argument("--phrases", type=int, choices=[1, 2, 4], default=4)
    parser.add_argument("--bhc", action="store_true")
    parser.add_argument(
        "--controls",
        type=Path,
        help="Optional explicit external schedule: NPY [phrases,4,8]",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.cache and not args.sample_id:
        parser.error("--cache requires --sample-id")
    if args.output.exists():
        parser.error("Use a new output directory")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.cache:
        z, u, codec_hash = cache_prefix(args.cache, args.split, args.sample_id)
    else:
        with np.load(args.prefix, allow_pickle=False) as data:
            z, u = data["latents"], data["controls"]
            codec_hash = str(data["codec_sha256"].item())
    if codec_hash != file_sha256(args.codec_checkpoint):
        raise ValueError("Prefix and frozen codec identity differ")
    if z.shape != (1, 6, 4, 10496) or u.shape != (1, 6, 4, 8):
        raise ValueError("Expected one six-phrase E4 prefix")
    if not np.isfinite(z).all() or not np.isfinite(u).all():
        raise ValueError("Prefix must contain finite values")
    schedule = (
        None if args.controls is None else np.load(args.controls, allow_pickle=False)
    )
    if schedule is not None and (
        schedule.shape != (args.phrases, 4, 8) or not np.isfinite(schedule).all()
    ):
        raise ValueError("External controls must be finite [phrases,4,8]")
    world, saved = load_restored(
        args.checkpoint,
        args.device,
        with_codec=True,
        codec_checkpoint=args.codec_checkpoint,
    )
    world.eval()
    state = world.observe(
        dict(
            latents=torch.from_numpy(z.astype(np.float32)).to(args.device),
            controls=torch.from_numpy(u.astype(np.float32)).to(args.device),
        )
    )
    symbols, controls, latents = [], [], []
    for phrase in range(args.phrases):
        supplied = (
            None
            if schedule is None
            else torch.as_tensor(
                schedule[phrase : phrase + 1], dtype=torch.float32, device=args.device
            )
        )
        state, output = world.step(state, controls=supplied, use_bhc=args.bhc)
        symbols.append(world.decode(output).sigmoid()[0].cpu().numpy())
        controls.append(output.member_controls[0].cpu().numpy())
        latents.append(output.pred_latents[0].cpu().numpy())
    args.output.mkdir(parents=True)
    symbols, controls = np.concatenate(symbols), np.concatenate(controls)
    counts = export_midi(symbols, controls, args.output / "continuation.mid")
    np.savez_compressed(
        args.output / "continuation.npz",
        segments=symbols,
        controls=controls,
        latents=np.concatenate(latents),
    )
    write_json(
        args.output / "generation.json",
        dict(
            artifact_scope="metric_tuning",
            checkpoint_sha256=file_sha256(args.checkpoint),
            codec_sha256=codec_hash,
            checkpoint_step=saved.get("extra", {}).get("step"),
            phrases=args.phrases,
            bars=args.phrases * 8,
            bhc=args.bhc,
            controls_mode=(
                "predicted_controls" if schedule is None else "external_controls"
            ),
            sample_id=args.sample_id,
            note_counts=counts,
            rendering="Fixed canonical-role GM programs; tempo clipped to 30..300 BPM for MIDI only",
        ),
    )
    print(args.output / "continuation.mid")


if __name__ == "__main__":
    main()
