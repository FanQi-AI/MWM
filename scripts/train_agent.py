"""Train an isolated E4 action adapter, behavior prior, actor and critic."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

import torch

from music_world_model.training.agent_config import (
    load_agent_config,
    validate_agent_config,
)
from music_world_model.training.agent_trainer import train_agent


def build_parser(description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=Path("configs/agent.json"))
    parser.add_argument(
        "--checkpoint", type=Path, help="Base predictor; never modified"
    )
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument(
        "--output", type=Path, help="New experiments/metric_tuning/<run_id>/ directory"
    )
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--calibration-updates", type=int)
    parser.add_argument("--bc-updates", type=int)
    parser.add_argument("--updates", type=int, help="Actor-critic updates")
    parser.add_argument(
        "--batch-size", type=int, help="Override batch size in all three stages"
    )
    parser.add_argument("--eval-windows", type=int)
    return parser


def resolved_arguments(args):
    config = load_agent_config(args.config)
    for arg, key in (
        ("checkpoint", "predictor_checkpoint"),
        ("codec_checkpoint", "codec_checkpoint"),
        ("cache_root", "cache_root"),
    ):
        value = getattr(args, arg)
        if value is not None:
            config[key] = str(value.resolve())
    for arg, section in (
        ("calibration_updates", "calibration"),
        ("bc_updates", "behavior_cloning"),
        ("updates", "actor_critic"),
    ):
        value = getattr(args, arg)
        if value is not None:
            config[section]["updates"] = value
    if args.seed is not None:
        config["seed"] = args.seed
    if args.batch_size is not None:
        for section in ("calibration", "behavior_cloning", "actor_critic"):
            config[section]["batch_size"] = args.batch_size
    if args.eval_windows is not None:
        config["evaluation"]["windows"] = args.eval_windows
    validate_agent_config(config)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = args.output or Path(
        f"experiments/metric_tuning/agent_{stamp}_seed{config['seed']}"
    )
    device = (
        ("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else args.device
    )
    return config, output, device


def main():
    args = build_parser().parse_args()
    config, output, device = resolved_arguments(args)
    print(f"Agent training output: {output}", flush=True)
    train_agent(config, output, device)
    print(output / "agent_policy.pt")


if __name__ == "__main__":
    main()
