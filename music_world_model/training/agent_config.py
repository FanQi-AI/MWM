"""Strict agent recipe loading and isolated run paths."""

import math
from pathlib import Path

from ..data import read_json
from ..planning.evaluator import GoalEvaluator


def load_agent_config(path):
    path = Path(path).resolve()
    config = read_json(path)
    if (
        config.get("schema") != "mwm-e4-agent-training-v1"
        or config.get("artifact_scope") != "metric_tuning"
    ):
        raise ValueError("Expected metric_tuning mwm-e4-agent-training-v1 config")
    for key in ("predictor_checkpoint", "codec_checkpoint", "data_config"):
        config[key] = str((path.parent / config[key]).resolve())
    if config.get("cache_root"):
        config["cache_root"] = str((path.parent / config["cache_root"]).resolve())
    validate_agent_config(config)
    return config


def validate_agent_config(config):
    def number(value, name, *, integer=False, minimum=0, inclusive=False):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"{name} must be a finite number")
        if integer and not isinstance(value, int):
            raise ValueError(f"{name} must be an integer")
        if value < minimum or (value == minimum and not inclusive):
            raise ValueError(f"Invalid {name}")

    if (
        config.get("schema") != "mwm-e4-agent-training-v1"
        or config.get("artifact_scope") != "metric_tuning"
    ):
        raise ValueError("Expected metric_tuning mwm-e4-agent-training-v1 config")
    number(config["seed"], "seed", integer=True, inclusive=True)
    if config["seed"] >= 2**32 - 1000:
        raise ValueError("seed is outside the NumPy sampler range")
    number(config["threads"], "threads", integer=True)
    number(config["policy"]["hidden_dim"], "hidden_dim", integer=True)
    for stage in ("calibration", "behavior_cloning", "actor_critic"):
        values = config[stage]
        for key in ("updates", "batch_size"):
            number(values[key], f"{stage}.{key}", integer=True)
        for key in ("lr", "clip"):
            number(values[key], f"{stage}.{key}")
        number(values["weight_decay"], f"{stage}.weight_decay", inclusive=True)
        number(values["eps"], f"{stage}.eps")
        if len(values["betas"]) != 2:
            raise ValueError(f"{stage}.betas must contain two values")
        for beta in values["betas"]:
            number(beta, f"{stage}.betas", inclusive=True)
            if beta >= 1:
                raise ValueError("AdamW betas must be in [0,1)")
    for key in ("latent_weight", "control_weight"):
        number(config["calibration"][key], key)
    for key in ("value_lr", "value_weight"):
        number(config["actor_critic"][key], key)
    number(
        config["actor_critic"]["behavior_kl_weight"],
        "behavior_kl_weight",
        inclusive=True,
    )
    probability = config["goals"]["coordinate_probability"]
    number(probability, "coordinate_probability")
    if probability > 1:
        raise ValueError("coordinate_probability must be <= 1")
    for section in ("actor_critic", "evaluation", "inference"):
        values = config[section]
        number(values["horizon"], f"{section}.horizon", integer=True)
        number(values["discount"], f"{section}.discount")
        if values["discount"] > 1 or type(values["use_bhc"]) is not bool:
            raise ValueError(f"Invalid {section} discount/use_bhc")
        if section != "actor_critic":
            for key in ("phrases", "candidates"):
                number(values[key], f"{section}.{key}", integer=True)
    number(config["inference"]["seed"], "inference.seed", integer=True, inclusive=True)
    number(config["evaluation"]["windows"], "evaluation.windows", integer=True)
    if not config["evaluation"]["goals"]:
        raise ValueError("At least one evaluation goal is required")
    reward = GoalEvaluator(**config["reward"])
    for key in ("tempo_scale", "density_scale"):
        number(getattr(reward, key), key)
    for key in ("offtarget_weight", "action_weight"):
        number(getattr(reward, key), key, inclusive=True)
    for key in ("activity_threshold", "track_fraction_threshold"):
        number(getattr(reward, key), key)
        if getattr(reward, key) > 1:
            raise ValueError(f"{key} must be <= 1")
    return config


def isolated_output(path):
    path = Path(path).resolve()
    parts = path.parts
    if not any(
        parts[i : i + 2] == ("experiments", "metric_tuning") and len(parts) > i + 2
        for i in range(len(parts) - 1)
    ):
        raise ValueError("Use experiments/metric_tuning/<run_id>/ for agent training")
    if path.exists():
        raise FileExistsError(
            "Use a new run directory; existing runs are never overwritten"
        )
    return path
