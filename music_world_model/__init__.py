"""Public compatibility exports, loaded only when requested.

Importing a leaf component must not construct the dependency graph of the
legacy full world model. Existing public names remain available lazily.
"""
from importlib import import_module

__all__ = ['ActionEncoder', 'BlockCausalLayer', 'BlockCausalTransformer', 'Decoder', 'Dynamics', 'Encoder', 'MAEReplacer', 'MLP', 'Modality', 'MultiheadSelfAttention', 'RMSNorm', 'MusicSegmentCodec', 'SpaceSelfAttentionModality', 'StructuredPlanState', 'MWMState', 'MWMAction', 'MusicWorldModel', 'TransitionOutput', 'ImaginedTrajectory', 'SegmentDecoder', 'SegmentEncoder', 'TaskEmbedder', 'TimeSelfAttention', 'TokenLayout', 'Tokenizer', 'add_sinusoidal_positions', 'lpips_on_mae_recon', 'pack_bottleneck_to_spatial', 'recon_loss_from_mae', 'sinusoid_table', 'temporal_patchify', 'temporal_unpatchify', 'unpack_spatial_to_bottleneck']

_EXPORTS = {'ActionEncoder': ('.world_model', 'ActionEncoder'), 'BlockCausalLayer': ('.core', 'BlockCausalLayer'), 'BlockCausalTransformer': ('.core', 'BlockCausalTransformer'), 'Decoder': ('.tokenizer', 'Decoder'), 'Dynamics': ('.world_model', 'Dynamics'), 'Encoder': ('.tokenizer', 'Encoder'), 'MAEReplacer': ('.core', 'MAEReplacer'), 'MLP': ('.core', 'MLP'), 'Modality': ('.modality', 'Modality'), 'MultiheadSelfAttention': ('.core', 'MultiheadSelfAttention'), 'RMSNorm': ('.core', 'RMSNorm'), 'MusicSegmentCodec': ('.models', 'MusicSegmentCodec'), 'SpaceSelfAttentionModality': ('.core', 'SpaceSelfAttentionModality'), 'StructuredPlanState': ('.plans', 'StructuredPlanState'), 'MWMState': ('.world', 'MWMState'), 'MWMAction': ('.world', 'MWMAction'), 'MusicWorldModel': ('.world', 'MusicWorldModel'), 'TransitionOutput': ('.world', 'TransitionOutput'), 'ImaginedTrajectory': ('.world', 'ImaginedTrajectory'), 'SegmentDecoder': ('.models', 'SegmentDecoder'), 'SegmentEncoder': ('.models', 'SegmentEncoder'), 'TaskEmbedder': ('.world_model', 'TaskEmbedder'), 'TimeSelfAttention': ('.core', 'TimeSelfAttention'), 'TokenLayout': ('.modality', 'TokenLayout'), 'Tokenizer': ('.tokenizer', 'Tokenizer'), 'add_sinusoidal_positions': ('.core', 'add_sinusoidal_positions'), 'lpips_on_mae_recon': ('.tokenizer', 'lpips_on_mae_recon'), 'pack_bottleneck_to_spatial': ('.tokenizer', 'pack_bottleneck_to_spatial'), 'recon_loss_from_mae': ('.tokenizer', 'recon_loss_from_mae'), 'sinusoid_table': ('.core', 'sinusoid_table'), 'temporal_patchify': ('.tokenizer', 'temporal_patchify'), 'temporal_unpatchify': ('.tokenizer', 'temporal_unpatchify'), 'unpack_spatial_to_bottleneck': ('.tokenizer', 'unpack_spatial_to_bottleneck')}

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
