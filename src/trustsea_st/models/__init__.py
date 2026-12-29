__all__ = ["TrustSEACore"]


def __getattr__(name):
    if name == "TrustSEACore":
        from .core import TrustSEACore

        return TrustSEACore
    raise AttributeError(name)
