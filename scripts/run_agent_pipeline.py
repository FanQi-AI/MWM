"""Train and evaluate the default isolated E4 agent recipe."""

import copy
from pathlib import Path

from music_world_model.data import write_json
from music_world_model.training.agent_evaluation import evaluate_agent
from music_world_model.training.agent_trainer import train_agent
from scripts.train_agent import build_parser, resolved_arguments


def run_pipeline(config, output, device="cpu"):
    output = Path(output)
    print(f"Agent pipeline output: {output}", flush=True)
    completion = train_agent(config, output, device)
    status = {
        "artifact_scope": "metric_tuning",
        "phase": "evaluation",
        "training": completion,
    }
    write_json(output / "pipeline_status.json", status)
    try:
        evaluation_config = copy.deepcopy(config)
        evaluation_config["predictor_checkpoint"] = str(
            (output / "agent_world.pt").resolve()
        )
        result = evaluate_agent(
            evaluation_config, output / "agent_policy.pt", output / "evaluation", device
        )
        status.update(
            phase="completed",
            evaluation={"windows": result["windows"], "songs": result["songs"]},
        )
        return status
    except BaseException as error:
        status.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "pipeline_status.json", status)


def main():
    args = build_parser(__doc__).parse_args()
    config, output, device = resolved_arguments(args)
    run_pipeline(config, output, device)
    print(
        f"Completed. Use {output / 'agent_world.pt'} with {output / 'agent_policy.pt'}"
    )


if __name__ == "__main__":
    main()
