import warnings

from ._ogden import Ogden

__all__ = ["Ogden"]


def __getattr__(name):
    if name == "GeneralizedInvariantsModel":
        warnings.warn(
            "`hyperelastic.models.stretches.GeneralizedInvariantsModel` is deprecated "
            "and will be removed in a future release. The adapter is a private part of "
            "the framework, use `hyperelastic.GeneralizedInvariantsFramework` instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from ...frameworks._generalized import _GeneralizedInvariantsModel

        return _GeneralizedInvariantsModel

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
