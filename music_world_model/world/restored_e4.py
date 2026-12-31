"""E4 planner, composed slow trajectory, BHC, adapter, and residual executor.

External controls define a conditional rollout. With no external controls,
the planner supplies member controls from its own observed/generated state.
"""

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import torch
from torch import nn

from ..correction.bhc import BoundaryHistoryCorrection
from ..models.high_level_planner import HighLevelPlanner
from ..models.latent_dynamics import LatentDynamicsModel
from ..models.plan_conditioned_dynamics import PlanConditionedLatentDynamics
from .state import MWMState
from .action import MWMAction
from .world_model import TransitionOutput, append_history, phrase_controls


@dataclass(frozen=True)
class RestoredConfig:
    latent_dim: int = 10496
    slow_dim: int = 512
    context_phrases: int = 6
    planner_width: int = 768
    planner_depth: int = 8
    planner_heads: int = 12
    executor_width: int = 768
    executor_depth: int = 12
    executor_heads: int = 12
    global_branch_dim: int = 512
    adapter_hidden_dim: int = 1024


class RestoredE4World(nn.Module):
    def __init__(self, config=RestoredConfig(), codec=None):
        super().__init__()
        c = self.config = config
        if not 0 < c.slow_dim < c.latent_dim or c.context_phrases < 1:
            raise ValueError("Invalid state dimensions or prefix length")
        # Independent global, member, horizon, and slow planner heads.
        self.planner = HighLevelPlanner(
            phrase_latent_dim=c.slow_dim,
            control_dim=9,
            global_plan_dim=c.slow_dim + 9,
            member_plan_dim=c.latent_dim + 8,
            horizon_plan_dim=c.slow_dim + 9,
            slow_plan_dim=c.slow_dim,
            num_members=4,
            horizon=4,
            context_member_dim=32,
            d_model=c.planner_width,
            depth=c.planner_depth,
            n_heads=c.planner_heads,
            dependent_heads=False,
            global_slow_mlp_heads=False,
            dropout=0.0,
        )
        core = LatentDynamicsModel(
            latent_dim=c.latent_dim,
            control_dim=8,
            slow_dim=c.slow_dim,
            d_model=c.executor_width,
            depth=c.executor_depth,
            n_heads=c.executor_heads,
            predict_delta=True,
            split_global_local=True,
            global_latent_dim=c.slow_dim,
            global_branch_dim=c.global_branch_dim,
            global_delta_scale=0.25,
            global_context_pool="last",
            local_condition_on_last_global=False,
            use_target_control=True,
            target_control_scale=0.5,
            target_tempo_scale=0.0,
            target_density_scale=1.0,
            target_instrumentation_scale=2.0,
            gated_residual=False,
            dropout=0.0,
        )
        self.executor = PlanConditionedLatentDynamics(
            core,
            global_plan_dim=c.slow_dim + 9,
            member_plan_dim=c.latent_dim + 8,
            horizon_plan_dim=c.slow_dim + 9,
            gated_residual=False,
            contextual_global_slow_gate=False,
            shared_memory_dim=c.planner_width,
            future_slow_adapter=True,
            future_slow_adapter_hidden_dim=c.adapter_hidden_dim,
            direct_action=False,
        )
        self.bhc = BoundaryHistoryCorrection()
        self.codec = codec
        if codec is not None:
            codec.eval().requires_grad_(False)
        # Raw codec coordinates pass through the network.
        # Frozen E4 scales are used by losses and diagnostics only.
        self.register_buffer("latent_mean", torch.zeros(c.latent_dim))
        self.register_buffer("latent_std", torch.ones(c.latent_dim))
        self.register_buffer("control_mean", torch.zeros(8))
        self.register_buffer("control_std", torch.ones(8))

    def train(self, mode=True):
        super().train(mode)
        if self.codec is not None:
            self.codec.eval()
        return self

    def set_statistics(self, statistics):
        for name in ("latent_mean", "latent_std", "control_mean", "control_std"):
            value = torch.as_tensor(statistics[name], device=getattr(self, name).device)
            if (
                value.shape != getattr(self, name).shape
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid frozen statistics: {name}")
            if name.endswith("_std") and (value <= 0).any():
                raise ValueError("Standard deviations must be positive")
            getattr(self, name).copy_(value)

    def normalize_latent(self, z):
        return (z - self.latent_mean) / self.latent_std

    def observe(self, prefix):
        z, u = prefix["latents"], prefix["controls"]
        c = self.config
        if z.shape[1:] != (c.context_phrases, 4, c.latent_dim):
            raise ValueError("Expected complete prefix in original segment packing")
        if u.shape != (*z.shape[:3], 8):
            raise ValueError("Controls must align with prefix segments")
        slow = z[..., : c.slow_dim].mean(2)
        s = slow[:, -1:, :].expand(-1, 4, -1)
        pc = phrase_controls(u.flatten(0, 1)).reshape(len(z), c.context_phrases, 9)
        return MWMState(z[:, -1], u[:, -1], s, s, slow, pc, u).validate()

    def plan(self, state, action=None):
        state.validate()
        if action is not None:
            if not isinstance(action, MWMAction):
                action = MWMAction(action)
            value = action.phrase_delta
            if value.shape[0] != state.fast_latent_history.shape[0]:
                raise ValueError("Action batch must match state batch")
            if value.device != state.fast_latent_history.device or value.dtype != state.fast_latent_history.dtype:
                raise ValueError("Action device/dtype must match state")
        else:
            value = None
        return self.planner(
            state.planner_latent_history,
            state.planner_control_history,
            state.planner_member_history.flatten(2),
            action=value,
        )["plan"]

    def step(self, state, action=None, *, controls=None, use_bhc=False, plan=None):
        """Own-state rollout. Explicit controls define a conditional experiment.

        ``plan`` is for training supervision / labelled interventions only.
        Ordinary generation derives both plan and controls from observed state.
        """
        state.validate()
        plan = self.plan(state, action=action) if plan is None else plan
        controls = plan.member_plan[..., :8] if controls is None else controls
        if controls.shape != (state.fast_latent_history.shape[0], 4, 8):
            raise ValueError("A phrase requires four eight-dimensional controls")
        _, raw = self.executor.build_slow_conditions(plan, context_len=4, target_len=4)
        corrected, memory = None, None
        if use_bhc:
            corrected, memory = self.bhc(
                raw, state.pre_adapter_slow_history, state.bhc_memory
            )
        used = raw if corrected is None else corrected
        result = self.executor.rollout(
            state.fast_latent_history,
            state.control_history,
            controls,
            plan,
            context_slow_override=state.pre_adapter_slow_history,
            future_slow_override=used,
            return_output=True,
        )
        # Boundary semantics: supplied controls and pre-adapter slow
        # become the next history. The adapted stream is recorded, not fed in
        # place of the pre-adapter stream.
        z = result.pred_latents
        next_state = MWMState(
            z,
            controls,
            used,
            result.adapted_slow,
            append_history(
                state.planner_latent_history,
                z[..., : self.config.slow_dim].mean(1)[:, None],
            ),
            append_history(
                state.planner_control_history, phrase_controls(controls)[:, None]
            ),
            append_history(state.planner_member_history, controls[:, None]),
            memory,
            plan,
        ).validate()
        return next_state, TransitionOutput(
            z, plan, controls, raw, corrected, result.adapted_slow
        )

    def imagine(self, state, actions, *, use_bhc=False):
        """Roll out a sequence of local actions without mutating the input state."""
        states, outputs = [state], []
        for action in actions:
            state, output = self.step(state, action=action, use_bhc=use_bhc)
            states.append(state)
            outputs.append(output)
        # Import lazily to keep the core model importable without planning code.
        from ..world.world_model import ImaginedTrajectory

        return ImaginedTrajectory(states, outputs)

    def decode(self, output):
        if self.codec is None:
            raise ValueError("Attach the frozen E4 codec before decoding")
        z = output.pred_latents
        logits = self.codec.decoder(z.flatten(0, 1))
        output.decoder_logits = logits.reshape(*z.shape[:2], *logits.shape[1:])
        return output.decoder_logits


def save_restored(path, world, *, codec_checkpoint, optimizer=None, extra=None):
    state = {k: v for k, v in world.state_dict().items() if not k.startswith("codec.")}
    codec_hash = None
    if Path(codec_checkpoint).is_file():
        with Path(codec_checkpoint).open("rb") as stream:
            codec_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    torch.save(
        dict(
            format="mwm-e4-restored-e3-residual-v1",
            config=asdict(world.config),
            world=state,
            # A checkpoint may be shared outside the training machine. Store
            # only the portable filename; callers can override it at load.
            codec_checkpoint=Path(codec_checkpoint).name,
            codec_sha256=codec_hash,
            extra=extra or {},
            optimizer=None if optimizer is None else optimizer.state_dict(),
        ),
        path,
    )


def load_restored(path, device="cpu", with_codec=False, codec_checkpoint=None):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("format") != "mwm-e4-restored-e3-residual-v1":
        raise ValueError("Expected restored residual checkpoint, not Flow or Core")
    world = RestoredE4World(RestoredConfig(**saved["config"]))
    world.load_state_dict(saved["world"], strict=True)
    if with_codec:
        from ..checkpoint import load_symbolic_codec

        expected = saved.get("codec_sha256") or saved.get("extra", {}).get(
            "protocol", {}
        ).get("config", {}).get("codec_sha256")
        codec_path = (
            Path(codec_checkpoint)
            if codec_checkpoint is not None
            else Path(path).resolve().parent / saved["codec_checkpoint"]
        )
        with codec_path.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected is None or actual != expected:
            raise ValueError("Frozen codec content hash is missing or changed")
        world.codec, _ = load_symbolic_codec(codec_path)
        world.codec.eval().requires_grad_(False)
    return world.to(device), saved
