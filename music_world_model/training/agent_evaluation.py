"""Held-out goal diagnostics for a fixed agent; no checkpoint selection."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..planning.agent import MusicAgent
from ..planning.checkpoint import load_policy
from ..planning.evaluator import GoalEvaluator
from ..planning.goal import goal_from_spec
from ..data import write_json, file_sha256
from .agent_data import prefix_batch
from .agent_trainer import load_training_assets, seed_runtime
from .agent_config import validate_agent_config


def validation_subset(dataset, indices, count):
    ordered = sorted(
        indices,
        key=lambda i: hashlib.sha256(
            dataset.windows[i]["sample_id"].encode()
        ).hexdigest(),
    )
    selected, songs = [], set()
    for index in ordered:
        song = dataset.windows[index]["shard"]
        if song not in songs:
            selected.append(index)
            songs.add(song)
        if len(selected) == count:
            return selected
    selected.extend(i for i in ordered if i not in selected)
    return selected[:count]


def check_policy_world(policy, saved, world, checkpoint):
    dimensions = {
        "latent_dim": world.config.latent_dim,
        "slow_dim": world.config.slow_dim,
        "planner_dim": world.config.slow_dim,
    }
    if any(policy.config[key] != value for key, value in dimensions.items()):
        raise ValueError("Policy and world dimensions differ")
    expected = saved.get("extra", {}).get("world_sha256")
    if expected is not None and expected != file_sha256(checkpoint):
        raise ValueError("Policy requires its paired calibrated world checkpoint")


@torch.no_grad()
def evaluate_agent(config, policy_checkpoint, output, device="cpu"):
    validate_agent_config(config)
    output = Path(output)
    if output.exists():
        raise FileExistsError("Use a new evaluation output directory")
    seed_runtime(config["seed"], config["threads"])
    world, _, validation, indices, _ = load_training_assets(config, device)
    policy, _, saved = load_policy(policy_checkpoint, device)
    policy.eval().requires_grad_(False)
    check_policy_world(policy, saved, world, config["predictor_checkpoint"])
    settings = config["evaluation"]
    indices = validation_subset(validation, indices, settings["windows"])
    evaluator = GoalEvaluator(**config["reward"])
    agent = MusicAgent(
        [world],
        policy,
        candidates=settings["candidates"],
        horizon=settings["horizon"],
        use_bhc=settings["use_bhc"],
        evaluator=evaluator,
        discount=settings["discount"],
    )
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with (output / "records.jsonl").open("w") as stream:
        for index in indices:
            origin = world.observe(
                prefix_batch(validation, [index], world.config, device)
            )
            for goal_index, spec in enumerate(settings["goals"]):
                goal = goal_from_spec(origin, spec)
                initial = origin.control_history.mean(1)
                for method in ("direct_policy", "candidate_search"):
                    state = origin
                    for phrase in range(settings["phrases"]):
                        decision = agent.act(
                            state, goal, planning=method == "candidate_search"
                        )
                        state, result = agent.advance(state, decision)
                        descriptor = evaluator.descriptor(world, result)
                        reward, terms = evaluator.score(
                            descriptor, goal, initial, decision.action.phrase_delta
                        )
                        if not torch.isfinite(reward).all():
                            raise FloatingPointError(
                                "Nonfinite agent evaluation reward"
                            )
                        row = {
                            "sample_id": validation.windows[index]["sample_id"],
                            "song_id": validation.windows[index]["shard"],
                            "method": method,
                            "goal_index": goal_index,
                            "goal": spec,
                            "phrase": phrase + 1,
                            "reward": float(reward[0]),
                            **{
                                key: float(terms[key][0])
                                for key in (
                                    "target_error",
                                    "offtarget_error",
                                    "action_cost",
                                )
                            },
                            "descriptor": descriptor[0].cpu().tolist(),
                            "action": decision.action.phrase_delta[0].cpu().tolist(),
                        }
                        rows.append(row)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
    # Keep goals separate and weight songs equally within each goal/method.
    metrics = {}
    for method in ("direct_policy", "candidate_search"):
        metrics[method] = {}
        for goal_index in range(len(settings["goals"])):
            selected = [
                row
                for row in rows
                if row["method"] == method and row["goal_index"] == goal_index
            ]
            songs = sorted({row["song_id"] for row in selected})
            metrics[method][str(goal_index)] = {
                key: float(
                    np.mean(
                        [
                            np.mean(
                                [row[key] for row in selected if row["song_id"] == song]
                            )
                            for song in songs
                        ]
                    )
                )
                for key in ("reward", "target_error", "offtarget_error", "action_cost")
            }
    result = {
        "artifact_scope": "metric_tuning",
        "split": "validation",
        "world_sha256": file_sha256(config["predictor_checkpoint"]),
        "codec_sha256": file_sha256(config["codec_checkpoint"]),
        "policy_sha256": file_sha256(policy_checkpoint),
        "sample_ids": [validation.windows[i]["sample_id"] for i in indices],
        "windows": len(indices),
        "songs": len({validation.windows[i]["shard"] for i in indices}),
        "settings": settings,
        "reward_config": config["reward"],
        "scores": metrics,
        "aggregation": "Equal song mean; average windows and phrases within each song; goals reported separately",
        "future_reference_loaded_for_rollout": False,
        "checkpoint_selection": False,
        "note": "Decoded symbolic goal diagnostics, not listening quality or causal intervention evidence.",
    }
    write_json(output / "summary.json", result)
    return result
