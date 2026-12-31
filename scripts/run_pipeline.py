"""Run an isolated audit, preflight, training, coverage check, and evaluation."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from music_world_model.data import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/e4.json")
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New run directory, e.g. experiments/metric_tuning/e4_seed7",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument(
        "--with-agent",
        action="store_true",
        help="Explicitly append isolated agent training and goal evaluation",
    )
    parser.add_argument("--agent-config", type=Path, default=Path("configs/agent.json"))
    args = parser.parse_args()
    output = args.output.resolve()
    if args.with_agent:
        from music_world_model.training.agent_config import isolated_output

        isolated_output(output)
        if not args.agent_config.is_file():
            parser.error("--agent-config must exist")
    output.mkdir(parents=True, exist_ok=False)
    (output / "logs").mkdir()
    config = str(Path(args.config).resolve())
    common = ["--config", config]
    data_args = (
        []
        if args.cache_root is None
        else ["--cache-root", str(args.cache_root.resolve())]
    )
    codec_args = (
        []
        if args.codec_checkpoint is None
        else ["--codec-checkpoint", str(args.codec_checkpoint.resolve())]
    )
    python = [sys.executable, "-m"]
    trainer = (
        python
        + ["scripts.train"]
        + common
        + data_args
        + codec_args
        + ["--device", args.device]
    )
    stages = [
        (
            "audit",
            python
            + ["scripts.audit_data"]
            + common
            + data_args
            + codec_args
            + ["--output", str(output / "data_audit.json")],
        ),
        (
            "preflight",
            trainer + ["--mode", "preflight", "--output", str(output / "preflight")],
        ),
        ("training", trainer + ["--mode", "train", "--output", str(output / "train")]),
        (
            "coverage",
            python
            + ["scripts.coverage"]
            + common
            + data_args
            + [
                "--train-dir",
                str(output / "train"),
                "--output",
                str(output / "training_coverage.json"),
            ],
        ),
    ]
    for mode in ("external_controls_diagnostic", "predicted_controls"):
        stages.append(
            (
                mode,
                trainer
                + [
                    "--mode",
                    "evaluate",
                    "--controls-mode",
                    mode,
                    "--checkpoint",
                    str(output / "train/final.pt"),
                    "--output",
                    str(output / mode),
                ],
            )
        )
    if args.with_agent:
        stages.append(
            (
                "agent",
                python
                + [
                    "scripts.run_agent_pipeline",
                    "--config",
                    str(args.agent_config.resolve()),
                    "--checkpoint",
                    str(output / "train/final.pt"),
                    "--output",
                    str(output / "agent"),
                    "--device",
                    args.device,
                ]
                + data_args
                + codec_args,
            )
        )
    state = dict(artifact_scope="metric_tuning", phase="prepared", stages=[])
    write_json(
        output / "MODEL_SCOPE.json",
        dict(
            artifact_scope="metric_tuning",
            is_original_model=False,
            eligible_as_default_model=False,
            scope_applies_to_descendants=True,
        ),
    )
    try:
        for name, command in stages:
            state["phase"] = name
            record = dict(
                stage=name,
                command=command,
                started_at=datetime.now(timezone.utc).isoformat(),
            )
            state["stages"].append(record)
            write_json(output / "status.json", state)
            print(f'{name}: {output / "logs" / (name + ".log")}', flush=True)
            with (output / "logs" / (name + ".log")).open("w") as stream:
                completed = subprocess.run(
                    command, stdout=stream, stderr=subprocess.STDOUT
                )
            record.update(
                returncode=completed.returncode,
                finished_at=datetime.now(timezone.utc).isoformat(),
            )
            if completed.returncode:
                raise RuntimeError(f"{name} failed; inspect logs/{name}.log")
        state["phase"] = "completed"
    except BaseException as error:
        state.update(phase="failed", error=str(error))
        raise
    finally:
        write_json(output / "status.json", state)


if __name__ == "__main__":
    main()
