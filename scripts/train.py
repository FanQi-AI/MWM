"""Joint E4 predictor training and evaluation with a frozen codec."""

from __future__ import annotations
import argparse
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import time

import numpy as np
import torch
import torch.nn.functional as F

from music_world_model.checkpoint import load_symbolic_codec
from music_world_model.config import load_config, load_data_config, load_statistics
from music_world_model.world.restored_e4 import (
    RestoredConfig,
    RestoredE4World,
    save_restored,
    load_restored,
)
from music_world_model.world.data import teacher_plan
from music_world_model.data import frozen_datasets, read_json, write_json, file_sha256
from evaluation.world_model.rollout_metrics import (
    probability_masks,
    masks_from_gt,
    events_from_masks,
    score_record,
    diagnostics,
)
from evaluation.world_model.bootstrap import event_ci, scalar_ci, prf


def select_windows(dataset, indices, count, label):
    # One window/song first, then fill in deterministic hash order.
    ordered = sorted(
        indices,
        key=lambda i: hashlib.sha256(
            (label + dataset.windows[i]["sample_id"]).encode()
        ).hexdigest(),
    )
    chosen, used = [], set()
    for i in ordered:
        song = dataset.windows[i]["shard"]
        if song not in used:
            chosen.append(i)
            used.add(song)
        if len(chosen) == count:
            return chosen
    chosen += [i for i in ordered if i not in chosen][: max(0, count - len(chosen))]
    return chosen


def batch(dataset, indices, context, device, *, decoded=False):
    prefix_z, prefix_u, future_z, future_u, grids, current_grids = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for i in indices:
        row = dataset.windows[i]
        d = dataset._load(row["shard"])
        t = row["target_index"]
        history = row["history_indices"][-context:]
        if len(history) != context or any(j >= t for j in history):
            raise ValueError("History alignment failure")
        valid = [j for j in history if j >= 0]
        if valid and (
            valid != list(range(valid[0], t))
            or not np.all(np.diff(d["start_bars"][valid + [t]]) == 8)
        ):
            raise ValueError("Prefix crosses a discontinuity")
        if not np.all(np.diff(d["start_bars"][t : t + 5]) == 8) or t + 5 > len(
            d["latents"]
        ):
            raise ValueError("Future crosses frozen eligibility boundary")
        cz = np.zeros((context, 4, 10496), np.float32)
        cu = np.zeros((context, 4, 8), np.float32)
        for slot, j in enumerate(history):
            if j >= 0:
                cz[slot], cu[slot] = d["latents"][j], d["controls"][j]
        prefix_z.append(cz)
        prefix_u.append(cu)
        future_z.append(d["latents"][t : t + 5])
        future_u.append(d["controls"][t : t + 5])
        if decoded:
            g = dataset._grid(row["shard"])
            grids.append(g[t : t + 4])
            current_grids.append(g[t - 1] if history[-1] >= 0 else np.zeros_like(g[t]))
    tensor = lambda x: torch.from_numpy(np.stack(x).astype(np.float32)).to(device)
    result = dict(
        context_latents=tensor(prefix_z),
        context_controls=tensor(prefix_u),
        future_latents=tensor(future_z),
        future_controls=tensor(future_u),
    )
    if decoded:
        result.update(grids=np.stack(grids), current_grids=np.stack(current_grids))
    return result


def initial(world, b):
    return world.observe(
        {"latents": b["context_latents"], "controls": b["context_controls"]}
    )


def loss(world, b, weights):
    state = initial(world, b)
    _, output = world.step(state, controls=b["future_controls"][:, 0], use_bhc=False)
    plan = output.planner_output
    target = teacher_plan(b, 0, world.config.slow_dim)
    s = world.config.slow_dim
    std = world.latent_std
    control_std = world.control_std
    # Density std in phrase controls has the same units as density itself.
    phrase_std = torch.cat([control_std[:2], control_std[1:2], control_std[2:]])

    def mse(p, g, scale):
        return ((p - g) / scale).square().mean()

    terms = dict(
        global_state=mse(
            output.pred_latents[..., :s], b["future_latents"][:, 0, :, :s], std[:s]
        ),
        detail_state=mse(
            output.pred_latents[..., s:], b["future_latents"][:, 0, :, s:], std[s:]
        ),
        global_plan=mse(
            plan.global_plan, target.global_plan, torch.cat([std[:s], phrase_std])
        ),
        slow_plan=mse(plan.slow_plan, target.slow_plan, std[:s]),
        member_plan=mse(
            plan.member_plan, target.member_plan, torch.cat([control_std, std])
        ),
        horizon_plan=mse(
            plan.horizon_plan, target.horizon_plan, torch.cat([phrase_std, std[:s]])
        ),
        member_controls=mse(
            plan.member_plan[..., :8], target.member_plan[..., :8], control_std
        ),
    )
    return sum(weights[k] * v for k, v in terms.items()), terms


def summarize(records):
    groups = defaultdict(list)
    for r in records:
        groups[(r["scope"], r["horizon"], r["model"], r["song_id"])].append(r)
    songs = {}
    for (scope, h, model, song), rows in groups.items():
        scalars = {
            k: np.mean([r["scalars"][k] for r in rows if r["scalars"][k] is not None])
            for k in rows[0]["scalars"]
            if any(r["scalars"][k] is not None for r in rows)
        }
        events = {
            k: {c: sum(r["events"][k][c] for r in rows) for c in ("tp", "fp", "fn")}
            for k in rows[0]["events"]
        }
        songs[(scope, h, model, song)] = {"scalars": scalars, "events": events}
    result = {}
    for scope, h, model in sorted({key[:3] for key in songs}):
        rows = {key[3]: r for key, r in songs.items() if key[:3] == (scope, h, model)}
        main = {
            k: scalar_ci(
                {song: r["scalars"][k] for song, r in rows.items()},
                resamples=1000,
                seed=0,
            )
            for k in (
                "rbde",
                "rhythm_jsd",
                "chroma_jsd",
                "role_structure_error",
                "tsse",
            )
        }
        events = {
            k: prf(
                {
                    c: sum(r["events"][k][c] for r in rows.values())
                    for c in ("tp", "fp", "fn")
                }
            )
            | {
                "ci95": event_ci(
                    {song: r["events"][k] for song, r in rows.items()},
                    resamples=1000,
                    seed=0,
                )
            }
            for k in ("onset", "activity", "addition", "deletion")
        }
        result.setdefault(scope, {}).setdefault(str(h), {})[model] = {
            "main": main,
            "events": events,
        }
    contrasts = {}
    for scope, h in sorted({key[:2] for key in songs}):
        pp = {key[3]: r for key, r in songs.items() if key[:3] == (scope, h, "PP")}
        bhc = {key[3]: r for key, r in songs.items() if key[:3] == (scope, h, "BHC")}
        assert set(pp) == set(bhc)
        contrasts.setdefault(scope, {})[str(h)] = {
            "main": {
                k: scalar_ci(
                    {
                        song: bhc[song]["scalars"][k] - pp[song]["scalars"][k]
                        for song in pp
                    },
                    resamples=1000,
                    seed=0,
                )
                for k in (
                    "rbde",
                    "rhythm_jsd",
                    "chroma_jsd",
                    "role_structure_error",
                    "tsse",
                )
            },
            "events": {
                k: {
                    "difference": {
                        r: result[scope][str(h)]["BHC"]["events"][k][r]
                        - result[scope][str(h)]["PP"]["events"][k][r]
                        for r in ("precision", "recall", "f1")
                    },
                    "ci95": event_ci(
                        {song: bhc[song]["events"][k] for song in pp},
                        reference={song: pp[song]["events"][k] for song in pp},
                        resamples=1000,
                        seed=0,
                    ),
                }
                for k in ("onset", "activity", "addition", "deletion")
            },
        }
    return {
        "scores": result,
        "bhc_minus_pp": contrasts,
        "songs": len({k[3] for k in songs}),
        "note": "Structure errors lower is better. No composite score or checkpoint picking.",
    }


@torch.no_grad()
def evaluate(
    world,
    dataset,
    indices,
    config,
    output,
    *,
    horizons=(1,),
    controls_mode="external_controls_diagnostic",
):
    world.eval()
    device = next(world.parameters()).device
    codec, _ = load_symbolic_codec(config["codec_checkpoint"])
    codec = codec.to(device).eval().requires_grad_(False)
    protocol = read_json(config["objective_config"])
    records = []
    maximum = max(horizons)
    for n, i in enumerate(indices):
        b = batch(dataset, [i], world.config.context_phrases, device, decoded=True)
        start = initial(world, b)
        states = {name: start for name in ("PP", "BHC")}
        sequences = {name: [] for name in ("PP", "BHC", "Persistence", "Oracle")}
        gt_masks = []
        cur_masks = masks_from_gt(b["current_grids"][0])
        wid = dataset.windows[i]["sample_id"]
        previous_gt = start.fast_latent_history
        for step in range(maximum):
            z = {
                "Persistence": start.fast_latent_history,
                "Oracle": b["future_latents"][:, step],
            }
            latent = {}
            for name in ("PP", "BHC"):
                prev = states[name]
                controls = (
                    b["future_controls"][:, step]
                    if controls_mode == "external_controls_diagnostic"
                    else None
                )
                states[name], out = world.step(
                    prev, controls=controls, use_bhc=name == "BHC"
                )
                z[name] = out.pred_latents
                latent[name] = diagnostics(
                    world,
                    z[name],
                    z["Oracle"],
                    prev.fast_latent_history,
                    previous_gt,
                    out,
                    states[name],
                )[0]
                used = (
                    out.raw_slow if out.corrected_slow is None else out.corrected_slow
                )
                latent[name]["slow_total_shift_rms"] = latent[name].pop(
                    "slow_correction_rms"
                )
                latent[name]["bhc_correction_rms"] = float(
                    (used - out.raw_slow).double().square().mean().sqrt()
                )
                latent[name]["slow_adapter_rms"] = float(
                    (out.adapted_slow - used).double().square().mean().sqrt()
                )
            for name in z:
                probabilities = (
                    codec.decoder(z[name].flatten(0, 1))
                    .sigmoid()
                    .reshape(1, 4, 6, 32, 128, 3)
                )
                sequences[name].append(probability_masks(probabilities)[0])
            gt_masks.append(masks_from_gt(b["grids"][0, step]))
            h = step + 1
            if h in horizons:
                for scope in ("terminal", "trajectory"):
                    gt = events_from_masks(
                        gt_masks[-1]
                        if scope == "terminal"
                        else np.concatenate(gt_masks, axis=1)
                    )
                    current = events_from_masks(
                        cur_masks
                        if scope == "terminal"
                        else np.concatenate([cur_masks] * h, axis=1)
                    )
                    for name in z:
                        masks = (
                            sequences[name][-1]
                            if scope == "terminal"
                            else np.concatenate(sequences[name], axis=1)
                        )
                        row, _ = score_record(
                            name,
                            wid,
                            0,
                            h,
                            scope,
                            events_from_masks(masks),
                            gt,
                            current,
                            protocol,
                            latent.get(name, {}),
                        )
                        row["controls_mode"] = controls_mode
                        row["evaluation_split"] = dataset.split
                        records.append(row)
            previous_gt = z["Oracle"]
        if (n + 1) % 8 == 0:
            write_json(
                output / "progress.json",
                {
                    "phase": "evaluation",
                    "complete_windows": n + 1,
                    "windows": len(indices),
                    "controls_mode": controls_mode,
                },
            )
    del codec
    output.mkdir(parents=True, exist_ok=True)
    with (output / "records.jsonl").open("w") as stream:
        for r in records:
            stream.write(json.dumps(r, allow_nan=False) + "\n")
    summary = summarize(records)
    summary.update(
        controls_mode=controls_mode,
        windows=len(indices),
        horizons=list(horizons),
        evaluation_split=dataset.split,
        training_memorization_only=dataset.split == "train",
    )
    write_json(output / "summary.json", summary)
    lines = [
        f"E4 planner and residual executor: {controls_mode}",
        "",
        f'{len(indices)} windows, {summary["songs"]} songs. Frozen codec and predictor; BHC changes only the correction flag.',
        (
            "TRAIN tiny-set memorization only; not held-out generalization."
            if dataset.split == "train"
            else "Held-out validation cohort."
        ),
        (
            "External-controls results are conditional diagnostics, not autonomous-generation evidence."
            if controls_mode == "external_controls_diagnostic"
            else "All future controls and latents are generated from the model state; no future target feedback."
        ),
        "",
        "| Scope | H | Model | RBDE ↓ | Rhythm JSD ↓ | Chroma JSD ↓ | RSE ↓ | TSSE ↓ | Onset F1 % | Activity F1 % |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scope, horizons_table in summary["scores"].items():
        for h, models in horizons_table.items():
            for name, values in models.items():
                v = [
                    values["main"][k]["mean"]
                    for k in (
                        "rbde",
                        "rhythm_jsd",
                        "chroma_jsd",
                        "role_structure_error",
                        "tsse",
                    )
                ]
                lines.append(
                    f"| {scope} | {h} | {name} | "
                    + " | ".join(f"{x:.5f}" for x in v)
                    + f' | {100*values["events"]["onset"]["f1"]:.3f} | {100*values["events"]["activity"]["f1"]:.3f} |'
                )
    lines += [
        "",
        "Paired song bootstrap (1000 draws, seed 0), individual metrics and BHC−PP contrasts: summary.json.",
        "Results apply to the stated cohort, controls condition, and rollout horizons.",
    ]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/e4.json")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--mode",
        choices=("preflight", "tiny", "train", "evaluate"),
        default="preflight",
    )
    p.add_argument("--checkpoint")
    p.add_argument(
        "--eval-windows",
        type=int,
        default=None,
        help="Default: full validation for evaluate; 32 diagnostic windows during training",
    )
    p.add_argument(
        "--codec-checkpoint", help="Explicit local path to the accepted frozen codec"
    )
    p.add_argument("--cache-root", help="Explicit local path to the prepared E4 cache")
    p.add_argument(
        "--controls-mode",
        choices=("external_controls_diagnostic", "predicted_controls"),
        default="external_controls_diagnostic",
    )
    a = p.parse_args()
    cfg = load_config(a.config)
    out = a.output
    if a.mode == "evaluate" and not a.checkpoint:
        p.error("Evaluation requires --checkpoint")
    if a.checkpoint and a.mode != "evaluate":
        p.error(
            "Training starts from random initialization; --checkpoint is for evaluation"
        )
    if a.eval_windows is None:
        a.eval_windows = 1760 if a.mode == "evaluate" else 32
    if a.eval_windows < 1:
        p.error("--eval-windows must be positive")
    if a.codec_checkpoint:
        cfg["codec_checkpoint"] = str(Path(a.codec_checkpoint).resolve())
    if (out / "protocol.json").exists():
        raise FileExistsError("Use a fresh output directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg["training"]["seed"])
    np.random.seed(cfg["training"]["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if file_sha256(cfg["codec_checkpoint"]) != cfg["codec_sha256"]:
        raise ValueError("Frozen codec checksum differs from the configured E4 codec")
    data_cfg = load_data_config(cfg["cache_config"])
    if a.cache_root:
        data_cfg["data"]["cache"] = str(Path(a.cache_root).resolve())
    train, val, indices = frozen_datasets(data_cfg, preload_train=a.mode == "train")
    if train.manifest["codec_sha256"] != cfg["codec_sha256"]:
        raise ValueError("Latent cache and codec identity differ")
    world = RestoredE4World(RestoredConfig(**cfg["model"]))
    statistics = load_statistics(cfg)
    world.set_statistics(statistics)
    if a.checkpoint:
        world, saved = load_restored(a.checkpoint)
        if asdict(world.config) != cfg["model"]:
            raise ValueError(
                "Checkpoint architecture differs from frozen configuration"
            )
        source_codec_hash = saved.get("codec_sha256") or saved.get("extra", {}).get(
            "protocol", {}
        ).get("config", {}).get("codec_sha256")
        if source_codec_hash != cfg["codec_sha256"]:
            raise ValueError("Checkpoint codec differs from evaluation codec")
        for key in ("latent_mean", "latent_std", "control_mean", "control_std"):
            expected = torch.as_tensor(statistics[key], dtype=getattr(world, key).dtype)
            if not torch.equal(getattr(world, key), expected):
                raise ValueError(f"Checkpoint normalization changed: {key}")
    world = world.to(a.device)
    project_root = Path(__file__).resolve().parents[1]
    public_cfg = dict(cfg)
    for key in ("codec_checkpoint", "normalization", "control_statistics", "cache_config", "objective_config"):
        public_cfg[key] = Path(cfg[key]).name
    protocol = dict(
        config=public_cfg,
        mode=a.mode,
        created_at=datetime.now(timezone.utc).isoformat(),
        artifact_scope="metric_tuning",
        parameters=sum(p.numel() for p in world.parameters()),
        trainable_parameters=sum(
            p.numel() for p in world.parameters() if p.requires_grad
        ),
        hashes={
            (
                str(path.resolve().relative_to(project_root))
                if path.resolve().is_relative_to(project_root)
                else "external_config/" + path.name
            ): file_sha256(path)
            for path in (
                Path(a.config),
                Path(__file__),
                project_root / "music_world_model/world/restored_e4.py",
                Path(cfg["normalization"]),
                Path(cfg["control_statistics"]),
                train.root / "manifest.json",
                train.root / "complete.json",
            )
        },
        training_windows=len(train),
        validation_windows=len(indices),
        init=(
            "strict E4 checkpoint"
            if a.checkpoint
            else "random planner/executor weights"
        ),
        checkpoint=(
            None
            if not a.checkpoint
            else {
                "path": "<checkpoint>",
                "sha256": file_sha256(a.checkpoint),
                "step": saved.get("extra", {}).get("step"),
            }
        ),
        architecture="E4 hierarchical codec, planner, residual executor, and BHC",
        no_future_latent_feedback=True,
        training_recipe_scope=cfg["training"]["recipe_scope"],
    )
    write_json(out / "protocol.json", protocol)
    write_json(
        out / "MODEL_SCOPE.json",
        dict(
            artifact_scope="metric_tuning",
            is_original_model=False,
            eligible_as_default_model=False,
            scope_applies_to_descendants=True,
        ),
    )
    source_paths = {
        Path(__file__),
        Path(a.config),
        Path(cfg["objective_config"]),
        Path(cfg["cache_config"]),
        Path(cfg["normalization"]),
        Path(cfg["control_statistics"]),
        Path(data_cfg["data"]["validation_ids"]),
    }
    if "training_ids" in data_cfg["data"]:
        source_paths.add(Path(data_cfg["data"]["training_ids"]))
    package_roots = [
        project_root / name for name in ("music_world_model", "evaluation", "scripts")
    ]
    for module in list(sys.modules.values()):
        name = getattr(module, "__file__", None)
        if (
            name
            and Path(name).is_file()
            and any(Path(name).resolve().is_relative_to(root) for root in package_roots)
            and name.endswith(".py")
        ):
            source_paths.add(Path(name))
    named_sources = {
        (
            str(path.resolve().relative_to(project_root))
            if path.resolve().is_relative_to(project_root)
            else "external_config/" + path.name
        ): path
        for path in sorted(source_paths)
    }
    source_manifest = {name: file_sha256(path) for name, path in named_sources.items()}
    write_json(out / "sources.json", source_manifest)
    with tarfile.open(out / "sources.tar.gz", "w:gz") as archive:
        for name, path in named_sources.items():
            archive.add(path, arcname=name)
    chosen = select_windows(
        train, train.continuation_indices, cfg["tiny"]["windows"], "restored-tiny:"
    )
    validation = select_windows(
        val, indices, min(a.eval_windows, len(indices)), "restored-val:"
    )
    write_json(
        out / "window_ids.json",
        {
            "tiny": [train.windows[i]["sample_id"] for i in chosen],
            "validation": [val.windows[i]["sample_id"] for i in validation],
        },
    )
    if a.mode == "evaluate":
        if not a.checkpoint:
            raise ValueError("Evaluation needs a trained checkpoint")
        evaluate(
            world,
            val,
            validation,
            cfg,
            out / "evaluation",
            horizons=(1, 2, 4),
            controls_mode=a.controls_mode,
        )
        return
    settings = cfg["training"] | (cfg["tiny"] if a.mode == "tiny" else {})
    updates = 1 if a.mode == "preflight" else settings["updates"]
    effective = (
        cfg["training"]["microbatch"]
        if a.mode == "preflight"
        else settings["effective_batch"]
    )
    micro = cfg["training"]["microbatch"]
    assert effective % micro == 0
    optimizer = torch.optim.AdamW(
        [p for p in world.parameters() if p.requires_grad],
        lr=settings["lr"],
        weight_decay=settings["weight_decay"],
    )
    pool = chosen if a.mode != "train" else list(range(len(train)))
    order = np.random.RandomState(cfg["training"]["seed"] + 7007)
    order_hash = hashlib.sha256()
    began = time.monotonic()
    first = None
    if a.mode == "tiny":
        evaluate(world, train, chosen, cfg, out / "initial", horizons=(1,))
    world.train()
    for step in range(1, updates + 1):
        selection = order.choice(
            pool, size=effective, replace=len(pool) < effective
        ).tolist()
        for i in selection:
            order_hash.update((train.windows[i]["sample_id"] + "\n").encode())
        optimizer.zero_grad(set_to_none=True)
        sums = defaultdict(float)
        for j in range(0, effective, micro):
            b = batch(
                train, selection[j : j + micro], world.config.context_phrases, a.device
            )
            total, terms = loss(world, b, settings["objective_weights"])
            if not torch.isfinite(total):
                raise FloatingPointError("Nonfinite training objective")
            (total * (micro / effective)).backward()
            for k, v in {"total": total, **terms}.items():
                sums[k] += float(v.detach()) * micro / effective
        gradient = float(
            torch.nn.utils.clip_grad_norm_(
                world.parameters(), settings["clip"], error_if_nonfinite=True
            )
        )
        optimizer.step()
        if first is None:
            first = sums["total"]
        record = dict(
            step=step,
            loss=dict(sums),
            gradient_norm=gradient,
            elapsed_seconds=time.monotonic() - began,
            sample_ids=[train.windows[i]["sample_id"] for i in selection],
            peak_vram_bytes=(
                torch.cuda.max_memory_allocated(a.device)
                if str(a.device).startswith("cuda")
                else 0
            ),
        )
        with (out / "training.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        write_json(
            out / "progress.json",
            record | {"phase": "training", "planned_updates": updates},
        )
        if step == 1 or step % 10 == 0:
            print(json.dumps(record), flush=True)
        if a.mode == "tiny" and step % settings["eval_interval"] == 0:
            evaluate(world, train, chosen, cfg, out / f"eval_{step:04d}", horizons=(1,))
            world.train()
        if a.mode == "train" and step % 500 == 0:
            save_restored(
                out / f"step_{step:04d}.pt",
                world,
                codec_checkpoint=cfg["codec_checkpoint"],
                extra={"step": step, "protocol": protocol},
            )
            evaluate(
                world,
                val,
                validation,
                cfg,
                out / f"eval_{step:04d}",
                horizons=(1, 2, 4),
                controls_mode="external_controls_diagnostic",
            )
            world.train()
    save_restored(
        out / "final.pt",
        world,
        codec_checkpoint=cfg["codec_checkpoint"],
        extra={"step": updates, "protocol": protocol},
    )
    write_json(
        out / "completion.json",
        dict(
            status="completed",
            updates=updates,
            first_loss=first,
            final_loss=sums["total"],
            data_order_sha256=order_hash.hexdigest(),
            wall_seconds=time.monotonic() - began,
            peak_vram_bytes=(
                torch.cuda.max_memory_allocated(a.device)
                if str(a.device).startswith("cuda")
                else 0
            ),
        ),
    )


if __name__ == "__main__":
    main()
