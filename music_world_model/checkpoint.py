import torch

from .models import (
    HighLevelPlanner,
    LatentDynamicsModel,
    MusicSegmentCodec,
    PhraseDynamicsModel,
    PhraseEncoder,
    PlanConditionedLatentDynamics,
)


def load_stage1_codec(checkpoint_path: str, *, map_location="cpu") -> tuple[MusicSegmentCodec, dict]:
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    model_args = ckpt.get("args", {})
    model = MusicSegmentCodec(
        hidden_dim=model_args.get("hidden_dim", 512),
        latent_dim=model_args.get("latent_dim", 256),
        global_latent_dim=model_args.get("global_latent_dim", 0),
        activity_pos_weight=model_args.get("activity_pos_weight", 12.0),
        onset_loss_weight=model_args.get("onset_loss_weight", 1.5),
        sustain_loss_weight=model_args.get("sustain_loss_weight", 1.0),
        velocity_loss_weight=model_args.get("velocity_loss_weight", 1.0),
        density_loss_weight=model_args.get("density_loss_weight", 2.0),
        sustain_context_weight=model_args.get("sustain_context_weight", 0.5),
        density_excess_only=not model_args.get("density_symmetric", False),
        activity_gamma=model_args.get("activity_gamma", 0.0),
    )
    model.load_state_dict(ckpt["model"], strict=False)
    return model, ckpt


def load_symbolic_codec(checkpoint_path: str, *, map_location="cpu"):
    """Load either the legacy codec or a hierarchical latent adapter."""
    ckpt = torch.load(checkpoint_path, map_location=map_location, weights_only=False, mmap=True)
    if isinstance(ckpt.get('config'), dict) and {'global_dim', 'track_dim', 'local_dim', 'local_tokens'} <= ckpt['config'].keys() and 'model' in ckpt:
        from .models.hierarchical_codec import HierarchicalMusicCodec
        from .models.hierarchical_codec_adapter import HierarchicalCodecAdapter
        codec = HierarchicalMusicCodec(**ckpt['config'])
        codec.load_state_dict(ckpt['model'], strict=True)
        return HierarchicalCodecAdapter(codec), ckpt
    return load_stage1_codec(checkpoint_path, map_location=map_location)


def codec_encoder_state(codec):
    """Exact encoder identity for safe decoder-only refinement overrides."""
    from .models.hierarchical_codec_adapter import HierarchicalCodecAdapter
    if isinstance(codec, HierarchicalCodecAdapter):
        return {k:v for k,v in codec.codec.state_dict().items() if not k.startswith('decoder.')}
    return codec.encoder.state_dict()


def load_stage2_dynamics(checkpoint_path: str, *, map_location="cpu") -> tuple[LatentDynamicsModel, dict]:
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    args = ckpt.get("args", {})
    predict_delta = args.get("predict_delta")
    if predict_delta is None:
        predict_delta = not args.get("absolute_latent", False)
    model = LatentDynamicsModel(
        latent_dim=int(ckpt["latent_dim"]),
        control_dim=int(ckpt["control_dim"]),
        slow_dim=int(ckpt.get("slow_dim", 0)),
        d_model=args.get("d_model", 256),
        n_heads=args.get("n_heads", 4),
        depth=args.get("depth", 4),
        predict_delta=predict_delta,
        gated_residual=args.get("gated_residual", False),
        deviation_gate=args.get("deviation_gate", False),
        split_global_local=args.get("split_global_local", False),
        global_latent_dim=args.get("global_latent_dim", 0),
        global_branch_dim=args.get("global_branch_dim", 0),
        global_delta_scale=args.get("global_delta_scale", 1.0),
        global_context_pool=args.get("global_context_pool", "last"),
        local_condition_on_last_global=args.get("local_condition_on_last_global", False),
        use_target_control=args.get("use_target_control", False),
        target_control_scale=args.get("target_control_scale", 1.0),
        target_tempo_scale=args.get("target_tempo_scale", 1.0),
        target_density_scale=args.get("target_density_scale", 1.0),
        target_instrumentation_scale=args.get("target_instrumentation_scale", 1.0),
        action_dim=args.get("action_dim", 0),
        action_scale=args.get("action_scale", 1.0),
    )
    model.load_state_dict(ckpt["model"], strict=False)
    return model, ckpt


def load_phrase_dynamics(checkpoint_path: str, *, map_location="cpu") -> tuple[PhraseEncoder | None, PhraseDynamicsModel, dict]:
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    args = ckpt.get("args", {})
    encoder = None
    if ckpt.get("encoder") is not None:
        encoder = PhraseEncoder(
            segment_latent_dim=int(ckpt["segment_latent_dim"]),
            phrase_latent_dim=int(args["phrase_latent_dim"]),
            d_model=int(args["encoder_d_model"]),
            depth=int(args["encoder_depth"]),
            control_dim=0,
        )
        encoder.load_state_dict(ckpt["encoder"])
    dynamics = PhraseDynamicsModel(
        phrase_latent_dim=int(args["phrase_latent_dim"]) if encoder is not None else int(ckpt["phrase_state_dim"]),
        control_dim=int(ckpt["control_dim"]),
        member_control_dim=int(ckpt.get("member_control_dim", 0)),
        member_pattern_dim=int(ckpt.get("member_pattern_dim", 0)),
        contrastive_dim=int(ckpt.get("contrastive_dim", 0)),
        d_model=int(args["d_model"]),
        n_heads=int(args["n_heads"]),
        depth=int(args["depth"]),
        dropout=float(args.get("dropout", 0.0)),
        predict_delta=args.get("predict_target", "absolute") == "absolute",
        aux_slow_dim=int(ckpt.get("aux_slow_dim", 0)),
        aux_phrase_dim=int(ckpt.get("aux_phrase_dim", 0)),
        model_type=args.get("dynamics_model_type", "transformer"),
        slow_bridge_mode=args.get("slow_bridge_mode", "direct"),
        stoch_latent_dim=int(args.get("stoch_latent_dim", 32)),
        posterior_target_mode=args.get("posterior_target_mode", "phrase"),
        detach_slow_from_phrase_head=bool(args.get("detach_slow_from_phrase_head", False)),
    )
    dynamics.load_state_dict(ckpt["dynamics"], strict=False)
    dynamics._predict_target_mode = args.get("predict_target", "absolute")
    dynamics._delta_loss_weight = float(args.get("delta_loss_weight", 0.0))
    dynamics._rollout_loss_weight = float(args.get("rollout_loss_weight", 0.0))
    dynamics._control_loss_weight = float(args.get("control_loss_weight", 0.0))
    dynamics._member_control_loss_weight = float(args.get("member_control_loss_weight", 0.0))
    dynamics._member_pattern_loss_weight = float(args.get("member_pattern_loss_weight", 0.0))
    dynamics._member_pattern_density_bins = int(args.get("member_pattern_density_bins", 5))
    dynamics._member_pattern_density_thresholds = (2.46875, 3.15625, 3.9375, 5.0625)
    dynamics._contrastive_loss_weight = float(args.get("contrastive_loss_weight", 0.0))
    dynamics._contrastive_temperature = float(args.get("contrastive_temperature", 0.1))
    dynamics._aux_slow_loss_weight = float(args.get("aux_slow_loss_weight", 0.0))
    dynamics._aux_target_kind = args.get("aux_target_kind", "")
    dynamics._aux_target_loss_weight = float(args.get("aux_target_loss_weight", 0.0))
    dynamics._aux_target_start_epoch = int(args.get("aux_target_start_epoch", 1))
    dynamics._aux_target_end_epoch = int(args.get("aux_target_end_epoch", 0))
    dynamics._rssm_kl_weight = float(args.get("rssm_kl_weight", 0.0))
    dynamics._rssm_free_nats = float(args.get("rssm_free_nats", 0.0))
    dynamics._prior_slow_loss_weight = float(args.get("prior_slow_loss_weight", 0.0))
    dynamics._prior_phrase_loss_weight = float(args.get("prior_phrase_loss_weight", 0.0))
    dynamics._posterior_target_mode = str(args.get("posterior_target_mode", "phrase"))
    dynamics._hierarchical_latent_loss_weight = float(args.get("hierarchical_latent_loss_weight", 0.0))
    dynamics._hierarchical_decoded_loss_weight = float(args.get("hierarchical_decoded_loss_weight", 0.0))
    return encoder, dynamics, ckpt


def load_high_level_planner(checkpoint_path: str, *, map_location="cpu") -> tuple[HighLevelPlanner, dict]:
    ckpt = torch.load(checkpoint_path, map_location=map_location)
    planner = HighLevelPlanner(
        phrase_latent_dim=int(ckpt["phrase_latent_dim"]),
        control_dim=int(ckpt["control_dim"]),
        global_plan_dim=int(ckpt["global_plan_dim"]),
        member_plan_dim=int(ckpt["member_plan_dim"]),
        horizon_plan_dim=int(ckpt["horizon_plan_dim"]),
        slow_plan_dim=int(ckpt["slow_plan_dim"]),
        num_members=int(ckpt["num_members"]),
        horizon=int(ckpt["horizon"]),
        context_member_dim=int(ckpt.get("context_member_dim", 0)),
        d_model=int(ckpt["args"].get("d_model", 128)),
        n_heads=int(ckpt["args"].get("n_heads", 4)),
        depth=int(ckpt["args"].get("depth", 2)),
        dropout=float(ckpt["args"].get("dropout", 0.0)),
        dependent_heads=bool(ckpt.get("planner_dependent_heads", ckpt["args"].get("planner_dependent_heads", False))),
        dependent_head_scale=float(
            ckpt.get("planner_dependent_head_scale", ckpt["args"].get("planner_dependent_head_scale", 1.0))
        ),
        global_slow_mlp_heads=bool(ckpt.get("global_slow_mlp_heads", ckpt["args"].get("global_slow_mlp_heads", False))),
    )
    planner.load_state_dict(ckpt["planner"], strict=False)
    return planner, ckpt


def build_plan_conditioned_stage2(
    stage2: LatentDynamicsModel,
    planner_ckpt: dict,
) -> PlanConditionedLatentDynamics:
    return PlanConditionedLatentDynamics(
        stage2,
        global_plan_dim=int(planner_ckpt["global_plan_dim"]),
        member_plan_dim=int(planner_ckpt["member_plan_dim"]),
        horizon_plan_dim=int(planner_ckpt["horizon_plan_dim"]),
        gated_residual=bool(
            planner_ckpt.get(
                "executor_gated_residual",
                planner_ckpt["args"].get("executor_gated_residual", False),
            )
        ),
        contextual_global_slow_gate=bool(
            planner_ckpt.get(
                "executor_contextual_global_slow_gate",
                planner_ckpt["args"].get("executor_contextual_global_slow_gate", False),
            )
        ),
        shared_memory_dim=int(planner_ckpt["args"].get("d_model", 0)),
    )
