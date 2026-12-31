"""Evaluate a fixed policy/world pair on held-out structured goals."""

import argparse
from pathlib import Path

from music_world_model.training.agent_config import load_agent_config
from music_world_model.training.agent_evaluation import evaluate_agent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agent.json"))
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Paired agent_world.pt"
    )
    parser.add_argument("--policy-checkpoint", type=Path, required=True)
    parser.add_argument("--codec-checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--windows", type=int, help="Explicit diagnostic cohort size")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_agent_config(args.config)
    config["predictor_checkpoint"] = str(args.checkpoint.resolve())
    if args.codec_checkpoint is not None:
        config["codec_checkpoint"] = str(args.codec_checkpoint.resolve())
    if args.cache_root is not None:
        config["cache_root"] = str(args.cache_root.resolve())
    if args.windows is not None:
        if args.windows < 1:
            parser.error("--windows must be positive")
        config["evaluation"]["windows"] = args.windows
    result = evaluate_agent(config, args.policy_checkpoint, args.output, args.device)
    print(
        f"Evaluated {result['windows']} validation windows: {args.output / 'summary.json'}"
    )


if __name__ == "__main__":
    main()
