"""Small real-codec integration test for isolated agent training and inference."""

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch

from music_world_model.data import file_sha256, write_json
from music_world_model.models.hierarchical_codec import HierarchicalMusicCodec
from music_world_model.models.action_policy import ActionPolicy, BehaviorPolicy
from music_world_model.models.value_model import ValueModel
from music_world_model.planning.checkpoint import load_policy
from music_world_model.planning.goal import StructuredGoal
from music_world_model.planning.support import ActionSupport
from music_world_model.training.agent_config import isolated_output, load_agent_config
from music_world_model.training.agent_data import prefix_batch
from music_world_model.training.agent_evaluation import check_policy_world
from music_world_model.training.agent_trainer import load_training_assets
from music_world_model.training.imagination import actor_value_loss
from music_world_model.world.restored_e4 import (
    RestoredConfig,
    RestoredE4World,
    save_restored,
)
from scripts.prepare_data import window_records


ROOT = Path(__file__).resolve().parents[1]


def synthetic_assets(root):
    torch.manual_seed(9)
    torch.set_num_threads(2)
    codec_config = dict(
        global_dim=8,
        track_dim=1,
        local_tokens=1,
        local_dim=2,
        hidden=8,
        decoder_type="token",
        decoder_width=8,
        decoder_depth=1,
        decoder_heads=2,
    )
    codec = HierarchicalMusicCodec(**codec_config)
    codec_path = root / "codec.pt"
    torch.save(
        dict(
            format="mwm-v4-hierarchical-codec",
            config=codec_config,
            model=codec.state_dict(),
        ),
        codec_path,
    )
    config = RestoredConfig(
        latent_dim=26,
        slow_dim=8,
        context_phrases=6,
        planner_width=16,
        planner_depth=1,
        planner_heads=4,
        executor_width=16,
        executor_depth=1,
        executor_heads=4,
        global_branch_dim=8,
        adapter_hidden_dim=16,
    )
    world = RestoredE4World(config).eval()
    predictor = root / "predictor.pt"
    save_restored(predictor, world, codec_checkpoint=codec_path)
    cache = root / "cache"
    codec_hash = file_sha256(codec_path)
    write_json(
        cache / "manifest.json",
        {"codec_sha256": codec_hash, "extract_sha256": "synthetic"},
    )
    complete = {}
    for split, song in (("train", "TrackTrain"), ("validation", "TrackValidation")):
        folder = cache / split
        folder.mkdir()
        controls = np.zeros((7, 4, 8), np.float32)
        controls[..., 0] = 0.5
        controls[..., 1] = (np.arange(7) ** 2)[:, None] * (
            0.1 if split == "train" else 10
        )
        controls[:, :, 2:] = 1
        latents = np.random.default_rng(9).normal(size=(7, 4, 26)).astype(np.float32)
        bars = np.arange(7) * 8
        np.savez(
            folder / (song + ".npz"),
            latents=latents,
            controls=controls,
            start_bars=bars,
        )
        write_json(
            folder / "index.json", [{"file": song + ".npz", "song": song, "phrases": 7}]
        )
        rows = list(
            window_records(
                song + ".npz", bars, controls, split, codec_hash, "synthetic"
            )
        )
        (folder / "windows.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        write_json(
            root / f"{split}_ids.json",
            [r["sample_id"] for r in rows if split == "train" or r["real_prefix"]],
        )
        complete[split] = {
            "index_sha256": file_sha256(folder / "index.json"),
            "windows_sha256": file_sha256(folder / "windows.jsonl"),
        }
    write_json(cache / "complete.json", complete)
    write_json(
        root / "data.json",
        {
            "data": {
                "cache": "cache",
                "training_ids": "train_ids.json",
                "validation_ids": "validation_ids.json",
                "training_windows": 3,
                "validation_windows": 2,
                "validation_songs": 1,
            }
        },
    )
    recipe = json.loads((ROOT / "configs/agent.json").read_text())
    recipe.update(
        predictor_checkpoint="predictor.pt",
        codec_checkpoint="codec.pt",
        data_config="data.json",
        threads=2,
    )
    recipe["policy"]["hidden_dim"] = 16
    for stage in ("calibration", "behavior_cloning", "actor_critic"):
        recipe[stage].update(updates=1, batch_size=1)
    recipe["actor_critic"]["horizon"] = 1
    recipe["evaluation"].update(
        windows=1, phrases=1, candidates=2, horizon=1, goals=[{"density_delta": 0.1}]
    )
    write_json(root / "agent.json", recipe)
    return root / "agent.json", predictor, codec_path


def cli(*args):
    result = subprocess.run(
        [sys.executable, "-m", *map(str, args)],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result


def test_agent_pipeline_trains_isolated_pair_and_generates_full_continuation(tmp_path):
    recipe, base, codec = synthetic_assets(tmp_path)
    before = file_sha256(base)
    codec_before = file_sha256(codec)
    output = tmp_path / "experiments/metric_tuning/agent_test"
    cli(
        "scripts.run_agent_pipeline",
        "--config",
        recipe,
        "--device",
        "cpu",
        "--output",
        output,
    )
    assert file_sha256(base) == before and file_sha256(codec) == codec_before
    assert (
        json.loads((output / "pipeline_status.json").read_text())["phase"]
        == "completed"
    )
    assert (
        json.loads((output / "MODEL_SCOPE.json").read_text())["artifact_scope"]
        == "metric_tuning"
    )
    original = torch.load(base, weights_only=False)["world"]
    calibrated = torch.load(output / "agent_world.pt", weights_only=False)["world"]
    changes = [
        key for key in original if not torch.equal(original[key], calibrated[key])
    ]
    assert changes and all(key.startswith("planner.action_in.") for key in changes)
    cloned = torch.load(output / "cloned_policy.pt", weights_only=False)
    final = torch.load(output / "agent_policy.pt", weights_only=False)
    assert all(
        torch.equal(value, final["behavior"][key])
        for key, value in cloned["behavior"].items()
    )
    assert any(
        not torch.equal(value, final["policy"][key])
        for key, value in cloned["policy"].items()
    )
    assert final["value"] is not None
    assert max(final["support"]["high"]) < 1  # validation density jumps are ten
    for name in ("calibration", "behavior_cloning", "actor_critic"):
        row = json.loads((output / f"{name}.jsonl").read_text())
        assert all("Train" in sample for sample in row["sample_ids"])
        assert np.isfinite(row["loss"])
    config = load_agent_config(recipe)
    world, train, _, _, _ = load_training_assets(config, "cpu")
    policy, _, saved = load_policy(output / "agent_policy.pt")
    with pytest.raises(ValueError, match="paired"):
        check_policy_world(policy, saved, world, base)
    prefix = prefix_batch(train, train.continuation_indices[:1], world.config, "cpu")
    path = tmp_path / "prefix.npz"
    np.savez(
        path, **{k: v.numpy() for k, v in prefix.items()}, codec_sha256=codec_before
    )
    destination = tmp_path / "generation"
    cli(
        "scripts.agent",
        "--config",
        recipe,
        "--checkpoint",
        output / "agent_world.pt",
        "--codec-checkpoint",
        codec,
        "--policy-checkpoint",
        output / "agent_policy.pt",
        "--prefix",
        path,
        "--instruction",
        "increase density by 0.1",
        "--phrases",
        3,
        "--direct-policy",
        "--device",
        "cpu",
        "--output",
        destination,
    )
    generated = torch.load(destination / "agent_output.pt", weights_only=False)
    assert generated["latents"].shape == (1, 12, 26)
    assert generated["latents"].device.type == "cpu"
    with np.load(destination / "continuation.npz") as data:
        assert data["segments"].shape == (12, 6, 32, 128, 3)
    assert (destination / "continuation.mid").stat().st_size > 0
    result = json.loads((output / "evaluation/summary.json").read_text())
    assert result["windows"] == 1 and result["split"] == "validation"
    assert set(result["scores"]) == {"direct_policy", "candidate_search"}
    assert result["future_reference_loaded_for_rollout"] is False
    # Exercise the cache source and planning branch through the real CLI too.
    cli(
        "scripts.agent",
        "--config",
        recipe,
        "--checkpoint",
        output / "agent_world.pt",
        "--codec-checkpoint",
        codec,
        "--policy-checkpoint",
        output / "agent_policy.pt",
        "--cache",
        tmp_path / "cache",
        "--split",
        "validation",
        "--sample-id",
        "TrackValidation.npz:8",
        "--instruction",
        "keep drums unchanged",
        "--phrases",
        1,
        "--candidates",
        2,
        "--horizon",
        1,
        "--device",
        "cpu",
        "--output",
        tmp_path / "planned_generation",
    )
    assert (tmp_path / "planned_generation/continuation.mid").is_file()
    # A second invocation must fail before modifying existing evidence.
    with pytest.raises(FileExistsError):
        isolated_output(output)


def test_score_function_actor_matches_fixed_action_gradient():
    torch.manual_seed(13)
    world = (
        RestoredE4World(
            RestoredConfig(
                latent_dim=26,
                slow_dim=8,
                planner_width=16,
                planner_depth=1,
                planner_heads=4,
                executor_width=16,
                executor_depth=1,
                executor_heads=4,
                global_branch_dim=8,
                adapter_hidden_dim=16,
            )
        )
        .eval()
        .requires_grad_(False)
    )
    state = world.observe(
        {"latents": torch.randn(1, 6, 4, 26), "controls": torch.ones(1, 6, 4, 8) * 0.5}
    )
    support = ActionSupport([-0.2, -0.3], [0.2, 0.3], [[False, True, False]] * 6)
    policy = ActionPolicy(26, 8, 8, support, hidden_dim=16)
    behavior = BehaviorPolicy(26, 8, 8, support, hidden_dim=16).requires_grad_(False)
    value = ValueModel(26, 8, 8, hidden_dim=16)
    for parameter in value.parameters():
        parameter.data.zero_()
    goal = StructuredGoal.from_delta(
        state, torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool)
    )

    class ConstantEvaluator:
        def descriptor(self, world, output):
            return torch.zeros(1, 8)

        def score(self, descriptor, goal, initial, action):
            return torch.ones(1), {}

    torch.manual_seed(19)
    loss, _ = actor_value_loss(
        world,
        policy,
        behavior,
        value,
        state,
        goal,
        horizon=1,
        beta=0,
        evaluator=ConstantEvaluator(),
    )
    actual = torch.autograd.grad(loss, policy.continuous.bias)[0]
    torch.manual_seed(19)
    action = policy.sample(state, goal).phrase_delta.detach()
    expected = torch.autograd.grad(
        -policy.log_prob(state, goal, action).mean(), policy.continuous.bias
    )[0]
    assert torch.allclose(actual, expected)
    assert actual[:2].abs().sum() > 0


def test_agent_configuration_rejects_invalid_budgets_and_output_paths(tmp_path):
    recipe, _, _ = synthetic_assets(tmp_path)
    for invalid in (0, -1, 1.5, True):
        config = json.loads(recipe.read_text())
        config["actor_critic"]["updates"] = invalid
        path = tmp_path / "bad.json"
        write_json(path, config)
        with pytest.raises(ValueError):
            load_agent_config(path)
    with pytest.raises(ValueError, match="metric_tuning"):
        isolated_output(tmp_path / "checkpoints")


def test_hold_only_support_has_finite_kl_gradients():
    from test_agent_stack import fixture

    _, state, _, _, goal = fixture()
    support = ActionSupport([0, 0], [0, 0], [[False, True, False]] * 6)
    policy = ActionPolicy(24, 8, 8, support, hidden_dim=16)
    behavior = BehaviorPolicy(24, 8, 8, support, hidden_dim=16).requires_grad_(False)
    kl = policy.behavior_kl(state, goal, behavior).mean()
    kl.backward()
    assert float(kl) == 0
    assert all(
        parameter.grad is None or torch.isfinite(parameter.grad).all()
        for parameter in policy.parameters()
    )


def test_prefix_reader_does_not_use_future_arrays(tmp_path):
    recipe, _, _ = synthetic_assets(tmp_path)
    world, train, _, _, _ = load_training_assets(load_agent_config(recipe), "cpu")
    index = train.continuation_indices[0]
    before = prefix_batch(train, [index], world.config, "cpu")
    row = train.windows[index]
    shard = train._load(row["shard"])
    shard["latents"][row["target_index"] :] = 999
    shard["controls"][row["target_index"] :] = 999
    after = prefix_batch(train, [index], world.config, "cpu")
    assert all(torch.equal(before[key], after[key]) for key in before)


def test_predictor_pipeline_only_adds_agent_when_requested(tmp_path, monkeypatch):
    from scripts import run_pipeline

    commands = []

    def record(command, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(run_pipeline.subprocess, "run", record)
    for enabled in (False, True):
        commands.clear()
        output = tmp_path / "experiments/metric_tuning" / str(enabled)
        args = [
            "run_pipeline",
            "--output",
            str(output),
            "--config",
            str(ROOT / "configs/e4.json"),
        ]
        if enabled:
            args += ["--with-agent", "--agent-config", str(ROOT / "configs/agent.json")]
        monkeypatch.setattr(sys, "argv", args)
        run_pipeline.main()
        agent_commands = [
            cmd for cmd in commands if "scripts.run_agent_pipeline" in cmd
        ]
        assert len(agent_commands) == int(enabled)
        if enabled:
            assert str(output / "train/final.pt") in agent_commands[0]
            assert str(output / "agent") in agent_commands[0]
