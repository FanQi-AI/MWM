"""Fixed-budget action calibration, policy cloning, and imagination training."""

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from ..config import load_data_config
from ..data import file_sha256, frozen_datasets, write_json
from ..models.action_policy import ActionPolicy, BehaviorPolicy
from ..models.value_model import ValueModel
from ..planning.checkpoint import save_policy
from ..planning.evaluator import GoalEvaluator
from ..planning.goal import goal_from_spec
from ..planning.support import ActionSupport
from ..world.action import MWMAction
from ..world.restored_e4 import load_restored, save_restored
from .agent_config import isolated_output, validate_agent_config
from .agent_data import action_goals, observed_actions, prefix_batch, transition_targets
from .imagination import actor_value_loss


def seed_runtime(seed, threads=4):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def load_training_assets(config, device):
    for key in ("predictor_checkpoint", "codec_checkpoint", "data_config"):
        if not Path(config[key]).is_file():
            raise FileNotFoundError(f"Missing {key}: {config[key]}")
    data_config = load_data_config(config["data_config"])
    if config.get("cache_root"):
        data_config["data"]["cache"] = config["cache_root"]
    train, validation, validation_indices = frozen_datasets(data_config)
    codec_hash = file_sha256(config["codec_checkpoint"])
    if any(
        dataset.manifest["codec_sha256"] != codec_hash
        for dataset in (train, validation)
    ):
        raise ValueError("Prepared cache and codec identity differ")
    world, _ = load_restored(
        config["predictor_checkpoint"],
        device,
        with_codec=True,
        codec_checkpoint=config["codec_checkpoint"],
    )
    world.eval().requires_grad_(False)
    return world, train, validation, validation_indices, data_config


def optimizer(module, config):
    return torch.optim.AdamW(
        [p for p in module.parameters() if p.requires_grad],
        lr=config["lr"],
        weight_decay=config["weight_decay"],
        betas=tuple(config["betas"]),
        eps=config["eps"],
    )


def update(loss, optim, parameters, clip):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    optim.zero_grad(set_to_none=True)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
    optim.step()
    return float(norm)


def calibrate_action(world, state, action, target_z, target_u, config):
    _, output = world.step(state, action=action, use_bhc=False)
    latent = ((output.pred_latents - target_z) / world.latent_std).square().mean()
    controls = ((output.member_controls - target_u) / world.control_std).square().mean()
    return config["latent_weight"] * latent + config["control_weight"] * controls, {
        "latent_mse": latent,
        "control_mse": controls,
    }


def snapshot_sources(output):
    root = Path(__file__).resolve().parents[2]
    paths = sorted(
        p
        for directory in ("music_world_model", "scripts", "evaluation")
        for p in (root / directory).rglob("*.py")
    )
    manifest = {}
    for path in paths:
        relative = path.relative_to(root)
        data = path.read_bytes()
        target = output / "source" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        manifest[relative.as_posix()] = hashlib.sha256(data).hexdigest()
    write_json(output / "source_sha256.json", manifest)


def train_agent(config, output, device="cpu"):
    """Train one isolated final-update policy and calibrated world copy.

    Validation is deliberately outside this function: no validation score
    influences action support, optimization, or checkpoint selection.
    """
    validate_agent_config(config)
    output = isolated_output(output)
    seed_runtime(config["seed"], config["threads"])
    world, train, _, _, data_config = load_training_assets(config, device)
    indices = train.continuation_indices
    if len(indices) < 2:
        raise ValueError("At least two training continuations are required")
    if any(
        config[key]["batch_size"] > len(indices)
        for key in ("calibration", "behavior_cloning", "actor_critic")
    ):
        raise ValueError("Batch size exceeds the training continuation cohort")
    actions = observed_actions(train, indices)
    support = ActionSupport.fit(actions).to(device)
    projected = support.project(actions.to(device))
    # Validate all goal schemas before creating a run or starting optimization.
    sample_state = world.observe(prefix_batch(train, indices[:1], world.config, device))
    for spec in config["evaluation"]["goals"]:
        goal_from_spec(sample_state, spec)
    identity = {
        "base_predictor": {
            "path": str(Path(config["predictor_checkpoint"]).resolve()),
            "sha256": file_sha256(config["predictor_checkpoint"]),
        },
        "codec": {
            "path": str(Path(config["codec_checkpoint"]).resolve()),
            "sha256": file_sha256(config["codec_checkpoint"]),
        },
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "MODEL_SCOPE.json",
        {
            "artifact_scope": "metric_tuning",
            "is_original_model": False,
            "eligible_as_default_model": False,
            "scope_applies_to_descendants": True,
            "description": "Agent training experiment / 指标调参变体",
            **identity,
        },
    )
    write_json(output / "config.json", config)
    write_json(output / "action_support.json", support.to_dict())
    ids = [train.windows[index]["sample_id"] for index in indices]
    write_json(output / "training_ids.json", ids)
    write_json(
        output / "protocol.json",
        {
            "artifact_scope": "metric_tuning",
            **identity,
            "config": config,
            "data_config": data_config,
            "world_config": asdict(world.config),
            "training_windows": len(indices),
            "training_songs": len({train.windows[i]["shard"] for i in indices}),
            "training_ids_sha256": file_sha256(output / "training_ids.json"),
            "cache_manifests": {
                f"{split}/{name}": file_sha256(train.root / split / name)
                for split in ("train", "validation")
                for name in ("index.json", "windows.jsonl")
            },
            "action_labels": "Observed next-phrase minus preceding-phrase source controls; role deltas thresholded at +/-0.25",
            "support": "Training-only continuous 1st/99th percentiles; observed role categories plus hold",
            "checkpoint_selection": "Fixed final update per stage; no validation selection",
            "precision": "FP32; TF32 disabled",
            "python_seed": config["seed"],
            "sampler_seed": config["seed"] + 1000,
            "torch_version": torch.__version__,
            "device": str(device),
            "numpy_version": np.__version__,
        },
    )
    snapshot_sources(output)
    status = {
        "artifact_scope": "metric_tuning",
        "phase": "prepared",
        "completed_stages": [],
    }
    write_json(output / "status.json", status)
    rng = np.random.RandomState(config["seed"] + 1000)

    def draw(size):
        positions = rng.choice(len(indices), size=size, replace=False)
        chosen = [indices[int(pos)] for pos in positions]
        state = world.observe(
            prefix_batch(train, chosen, world.config, device)
        ).detach()
        return chosen, state, projected[torch.as_tensor(positions, device=device)]

    def log(stream, step, chosen, terms, norm):
        row = {
            "step": step,
            "sample_ids": [train.windows[i]["sample_id"] for i in chosen],
            "gradient_norm": norm,
            **{k: float(v.detach()) for k, v in terms.items()},
        }
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        if step == 1 or step % 50 == 0:
            print(
                json.dumps(
                    {
                        "phase": status["phase"],
                        **{k: v for k, v in row.items() if k != "sample_ids"},
                    }
                ),
                flush=True,
            )

    def begin(phase):
        status["phase"] = phase
        write_json(output / "status.json", status)

    try:
        begin("action_calibration")
        world.planner.action_in.requires_grad_(True)
        parameters = list(world.planner.action_in.parameters())
        settings = config["calibration"]
        optim = optimizer(world.planner.action_in, settings)
        with (output / "calibration.jsonl").open("w") as stream:
            for step in range(1, settings["updates"] + 1):
                chosen, state, action = draw(settings["batch_size"])
                z, u = transition_targets(train, chosen, device)
                loss, terms = calibrate_action(
                    world, state, MWMAction(action), z, u, settings
                )
                norm = update(loss, optim, parameters, settings["clip"])
                log(stream, step, chosen, {"loss": loss, **terms}, norm)
        world.requires_grad_(False)
        extra = {
            "artifact_scope": "metric_tuning",
            **identity,
            "action_calibration": {
                "config": settings,
                "trainable_parameters": [
                    "planner.action_in.weight",
                    "planner.action_in.bias",
                ],
            },
        }
        save_restored(
            output / "agent_world.pt",
            world,
            codec_checkpoint=config["codec_checkpoint"],
            extra=extra,
        )
        world_hash = file_sha256(output / "agent_world.pt")
        status["completed_stages"].append("action_calibration")
        del optim

        dimensions = dict(
            latent_dim=world.config.latent_dim,
            slow_dim=world.config.slow_dim,
            planner_dim=world.config.slow_dim,
            hidden_dim=config["policy"]["hidden_dim"],
        )
        policy = ActionPolicy(**dimensions, support=support).to(device)
        behavior = BehaviorPolicy(**dimensions, support=support).to(device)
        value = ValueModel(**dimensions).to(device)
        begin("behavior_cloning")
        settings = config["behavior_cloning"]
        parameters = list(policy.parameters()) + list(behavior.parameters())
        optim = torch.optim.AdamW(
            parameters,
            lr=settings["lr"],
            weight_decay=settings["weight_decay"],
            betas=tuple(settings["betas"]),
            eps=settings["eps"],
        )
        with (output / "behavior_cloning.jsonl").open("w") as stream:
            for step in range(1, settings["updates"] + 1):
                chosen, state, action = draw(settings["batch_size"])
                goal = action_goals(
                    state, action, config["goals"]["coordinate_probability"]
                )
                behavior_loss = -behavior.log_prob(state, None, action).mean()
                policy_loss = -policy.log_prob(state, goal, action).mean()
                loss = behavior_loss + policy_loss
                norm = update(loss, optim, parameters, settings["clip"])
                log(
                    stream,
                    step,
                    chosen,
                    {
                        "loss": loss,
                        "behavior_nll": behavior_loss,
                        "policy_nll": policy_loss,
                    },
                    norm,
                )
        behavior.eval().requires_grad_(False)
        extra.update(world_sha256=world_hash, training_config=config)
        save_policy(
            output / "cloned_policy.pt",
            policy,
            behavior,
            extra={**extra, "stage": "behavior_cloning"},
        )
        status["completed_stages"].append("behavior_cloning")

        begin("actor_critic")
        settings = config["actor_critic"]
        evaluator = GoalEvaluator(**config["reward"])
        parameters = list(policy.parameters()) + list(value.parameters())
        optim = torch.optim.AdamW(
            [
                {"params": policy.parameters(), "lr": settings["lr"]},
                {"params": value.parameters(), "lr": settings["value_lr"]},
            ],
            weight_decay=settings["weight_decay"],
            betas=tuple(settings["betas"]),
            eps=settings["eps"],
        )
        with (output / "actor_critic.jsonl").open("w") as stream:
            for step in range(1, settings["updates"] + 1):
                chosen, state, action = draw(settings["batch_size"])
                goal = action_goals(
                    state, action, config["goals"]["coordinate_probability"]
                )
                loss, terms = actor_value_loss(
                    world,
                    policy,
                    behavior,
                    value,
                    state,
                    goal,
                    horizon=settings["horizon"],
                    discount=settings["discount"],
                    beta=settings["behavior_kl_weight"],
                    value_weight=settings["value_weight"],
                    use_bhc=settings["use_bhc"],
                    evaluator=evaluator,
                )
                norm = update(loss, optim, parameters, settings["clip"])
                log(stream, step, chosen, {"loss": loss, **terms}, norm)
        save_policy(
            output / "agent_policy.pt",
            policy,
            behavior,
            value_model=value,
            extra={**extra, "stage": "actor_critic", "updates": settings["updates"]},
        )
        status["completed_stages"].append("actor_critic")
        if (
            file_sha256(config["predictor_checkpoint"])
            != identity["base_predictor"]["sha256"]
        ):
            raise RuntimeError("Base predictor changed during training")
        completion = {
            "artifact_scope": "metric_tuning",
            "status": "completed",
            **identity,
            "world_sha256": world_hash,
            "policy_sha256": file_sha256(output / "agent_policy.pt"),
            "stages": {
                k: config[k]["updates"]
                for k in ("calibration", "behavior_cloning", "actor_critic")
            },
            "checkpoint_selection": "final fixed update",
            "validation_used_for_training": False,
        }
        write_json(output / "completion.json", completion)
        status["phase"] = "completed"
        return completion
    except BaseException as error:
        status.update(phase="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "status.json", status)
