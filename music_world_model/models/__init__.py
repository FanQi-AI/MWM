"""Public compatibility exports, loaded only when requested.

Importing a leaf component must not construct the dependency graph of the
legacy full world model. Existing public names remain available lazily.
"""
from importlib import import_module

__all__ = ['HighLevelPlanner', 'LatentDynamicsModel', 'LatentRecoveryCorrector', 'MusicSegmentCodec', 'PlanConditionedLatentDynamics', 'PhraseDynamicsModel', 'PhraseEncoder', 'SegmentDecoder', 'SegmentEncoder']

_EXPORTS = {'HighLevelPlanner': ('.high_level_planner', 'HighLevelPlanner'), 'LatentDynamicsModel': ('.latent_dynamics', 'LatentDynamicsModel'), 'LatentRecoveryCorrector': ('.latent_recovery_corrector', 'LatentRecoveryCorrector'), 'MusicSegmentCodec': ('.codec', 'MusicSegmentCodec'), 'PlanConditionedLatentDynamics': ('.plan_conditioned_dynamics', 'PlanConditionedLatentDynamics'), 'PhraseDynamicsModel': ('.phrase_dynamics', 'PhraseDynamicsModel'), 'PhraseEncoder': ('.phrase_encoder', 'PhraseEncoder'), 'SegmentDecoder': ('.decoder', 'SegmentDecoder'), 'SegmentEncoder': ('.encoder', 'SegmentEncoder')}

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
