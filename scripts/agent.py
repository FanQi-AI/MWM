"""Run the E4 agent with local or optional OpenAI-compatible goal control."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from music_world_model.language import (
    InstructionEncoder,
    LLMControlConfig,
    LLMGoalController,
)
from music_world_model.planning.agent import MusicAgent
from music_world_model.planning.checkpoint import load_policy
from music_world_model.planning.goal import goal_from_spec
from music_world_model.world.restored_e4 import load_restored
from music_world_model.training.agent_config import load_agent_config
from music_world_model.training.agent_evaluation import check_policy_world
from music_world_model.training.agent_trainer import seed_runtime
from music_world_model.planning.evaluator import GoalEvaluator
from music_world_model.representations.midi_export import export_midi
from scripts.infer import cache_prefix


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/agent.json"))
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--codec-checkpoint", required=True, type=Path)
    parser.add_argument("--policy-checkpoint", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cache", type=Path)
    source.add_argument("--prefix", type=Path)
    parser.add_argument(
        "--split", choices=["train", "validation"], default="validation"
    )
    parser.add_argument("--sample-id")
    goal = parser.add_mutually_exclusive_group(required=True)
    goal.add_argument("--goal-json", type=Path)
    goal.add_argument("--instruction")
    parser.add_argument("--phrases", type=int)
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--horizon", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--control-mode",
        choices=["local", "llm_api"],
        default="local",
        help="local bounded grammar or an opt-in OpenAI-compatible goal translator",
    )
    parser.add_argument(
        "--llm-base-url",
        help="OpenAI-compatible API base URL; defaults to OPENAI_BASE_URL",
    )
    parser.add_argument(
        "--llm-model", help="API model; defaults to OPENAI_MODEL or gpt-4o-mini"
    )
    parser.add_argument(
        "--llm-api-key-env",
        default="OPENAI_API_KEY",
        help="Environment variable containing the API key (never written to outputs)",
    )
    parser.add_argument("--llm-timeout", type=float, default=30.0)
    parser.add_argument("--bhc", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--direct-policy", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = load_agent_config(args.config)
    defaults = config["inference"]
    for key in ("phrases", "candidates", "horizon", "seed"):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])
    if args.bhc is None:
        args.bhc = defaults["use_bhc"]
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    seed_runtime(args.seed, config["threads"])
    if args.cache and not args.sample_id:
        parser.error("--cache requires --sample-id")
    if args.output.exists():
        parser.error("Use a new output directory")
    if args.phrases < 1 or args.candidates < 1 or args.horizon < 1:
        parser.error("phrases/candidates/horizon must be positive")
    world, saved = load_restored(
        args.checkpoint,
        args.device,
        with_codec=True,
        codec_checkpoint=args.codec_checkpoint,
    )
    world.eval().requires_grad_(False)
    if args.cache:
        z, u, codec_hash = cache_prefix(
            args.cache,
            args.split,
            args.sample_id,
            world.config.context_phrases,
            world.config.latent_dim,
        )
    else:
        with np.load(args.prefix, allow_pickle=False) as data:
            z, u, codec_hash = (
                data["latents"],
                data["controls"],
                str(data["codec_sha256"].item()),
            )
    from music_world_model.data import file_sha256, write_json

    if codec_hash != file_sha256(args.codec_checkpoint):
        raise ValueError("Prefix and frozen codec identity differ")
    expected = (1, world.config.context_phrases, 4, world.config.latent_dim)
    if z.shape != expected or u.shape != (*expected[:3], 8):
        raise ValueError("Prefix dimensions differ from the world checkpoint")
    if not np.isfinite(z).all() or not np.isfinite(u).all():
        raise ValueError("Prefix values must be finite")
    policy, _, policy_saved = load_policy(args.policy_checkpoint, args.device)
    check_policy_world(policy, policy_saved, world, args.checkpoint)
    policy.eval()
    state = world.observe(
        {
            "latents": torch.from_numpy(z.astype(np.float32)).to(args.device),
            "controls": torch.from_numpy(u.astype(np.float32)).to(args.device),
        }
    )
    program = None
    controller = None
    goal_specs = None
    if args.control_mode == "llm_api":
        if not args.instruction:
            parser.error("--control-mode llm_api requires --instruction")
        controller = LLMGoalController(
            LLMControlConfig.from_environment(
                base_url=args.llm_base_url,
                model=args.llm_model,
                api_key_env=args.llm_api_key_env,
                timeout=args.llm_timeout,
            )
        )
        goal_specs = controller.plan(args.instruction, phrases=args.phrases)
        goal_record = {
            "mode": "llm_api",
            "instruction": args.instruction,
            "goals": goal_specs,
        }
    else:
        program = (
            InstructionEncoder().encode(args.instruction) if args.instruction else None
        )
        spec = program.spec if program else json.loads(args.goal_json.read_text())
        goal_record = spec
    origin = state
    agent = MusicAgent(
        [world],
        policy,
        candidates=args.candidates,
        horizon=args.horizon,
        use_bhc=args.bhc,
        evaluator=GoalEvaluator(**config["reward"]),
        discount=defaults["discount"],
    )
    rows = []
    latents, controls, symbols = [], [], []
    for index in range(args.phrases):
        if goal_specs is not None:
            target = goal_from_spec(state, goal_specs[index])
        elif program:
            target = program.goal(origin, phrase_index=index, phrases=args.phrases)
        else:
            target = goal_from_spec(origin, goal_record)
        decision = agent.act(state, target, planning=not args.direct_policy)
        state, output = agent.advance(state, decision)
        latents.append(output.pred_latents.detach().cpu())
        controls.append(output.member_controls.detach().cpu())
        symbols.append(world.decode(output).sigmoid()[0].cpu().numpy())
        row = {
            "phrase": index + 1,
            "goal_spec": goal_specs[index] if goal_specs else goal_record,
            "goal_target": target.target[0].cpu().tolist(),
            "goal_mask": target.mask[0].cpu().tolist(),
            "action": decision.action.phrase_delta[0].cpu().tolist(),
        }
        if decision.planning is not None:
            row["selected_candidate"] = int(decision.planning.selected_indices[0])
            row["candidate_returns"] = (
                decision.planning.robust_returns[:, 0].cpu().tolist()
            )
        rows.append(row)
    args.output.mkdir(parents=True)
    latents = torch.cat(latents, dim=1)
    controls = torch.cat(controls, dim=1)
    symbols = np.concatenate(symbols)
    counts = export_midi(symbols, controls[0].numpy(), args.output / "continuation.mid")
    np.savez_compressed(
        args.output / "continuation.npz",
        segments=symbols,
        controls=controls[0].numpy(),
        latents=latents[0].numpy(),
    )
    torch.save(
        {
            "artifact_scope": "metric_tuning",
            "latents": latents,
            "controls": controls,
            "goal": goal_record,
            "decisions": rows,
        },
        args.output / "agent_output.pt",
    )
    write_json(
        args.output / "decisions.json",
        {"artifact_scope": "metric_tuning", "decisions": rows},
    )
    write_json(
        args.output / "run.json",
        {
            "artifact_scope": "metric_tuning",
            "checkpoint": file_sha256(args.checkpoint),
            "policy_checkpoint": file_sha256(args.policy_checkpoint),
            "codec": codec_hash,
            "phrases": args.phrases,
            "seed": args.seed,
            "bhc": args.bhc,
            "candidates": args.candidates,
            "horizon": args.horizon,
            "discount": defaults["discount"],
            "reward_config": config["reward"],
            "config_sha256": file_sha256(args.config),
            "sample_id": args.sample_id,
            "split": args.split if args.cache else None,
            "prefix_sha256": file_sha256(args.prefix) if args.prefix else None,
            "rendering": "Fixed canonical-role GM programs; MIDI tempo clipped to 30..300 BPM",
            "note_counts": counts,
            "planning": not args.direct_policy,
            "future_payloads_loaded": False,
            "control_mode": args.control_mode,
            "llm_api": (
                None
                if controller is None
                else {
                    "protocol": "openai_chat_completions",
                    "model": controller.config.model,
                    "api_key_env": controller.config.api_key_env,
                    "request_count": 1,
                    "raw_prefix_sent": False,
                }
            ),
        },
    )
    print(args.output / "continuation.mid")


if __name__ == "__main__":
    main()
