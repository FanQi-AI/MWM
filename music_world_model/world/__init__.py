"""Public compatibility exports, loaded only when requested.

Importing a leaf component must not construct the dependency graph of the
legacy full world model. Existing public names remain available lazily.
"""
from importlib import import_module

__all__ = ['MWMState', 'MWMAction', 'MusicWorldModel', 'TransitionOutput', 'ImaginedTrajectory']

_EXPORTS = {'MWMState': ('.state', 'MWMState'), 'MWMAction': ('.action', 'MWMAction'), 'MusicWorldModel': ('.world_model', 'MusicWorldModel'), 'TransitionOutput': ('.world_model', 'TransitionOutput'), 'ImaginedTrajectory': ('.world_model', 'ImaginedTrajectory')}

def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = getattr(import_module(module, __name__), attribute)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
