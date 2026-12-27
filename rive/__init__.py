"""RIVE inference API. Import the editor only when requested."""
__all__ = ["RIVE"]


def __getattr__(name):
    if name == "RIVE":
        from .engine import RIVE
        return RIVE
    raise AttributeError(name)
