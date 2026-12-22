r"""Containers for the partial derivatives of the strain energy function, which are
returned by the ``gradient()`` and ``hessian()`` methods of the material models.

A model only provides the derivatives on which the strain energy function depends, all
other derivatives are ``None`` (default). The order of the fields doesn't matter, as
all fields are keyword-only.

Examples
--------
>>> from hyperelastic.models import InvariantsGradient, InvariantsHessian

>>> class NeoHookeTwoParameter:
...     "W = C10 (I1 - 3) + K (I3 - 1)^2 / 2"
...
...     def gradient(self, I1, I2, I3, statevars):
...         return InvariantsGradient(dWdI1=0.5 + 0 * I1, dWdI3=10 * (I3 - 1))
...
...     def hessian(self, I1, I2, I3, statevars):
...         return InvariantsHessian(d2WdI3dI3=10 + 0 * I3)
"""

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InvariantsGradient:
    r"""The partial derivatives of the strain energy function w.r.t. the invariants
    of the right Cauchy-Green deformation tensor.

    Attributes
    ----------
    dWdI1, dWdI2, dWdI3 : ndarray or None
        The partial derivatives :math:`\partial \psi / \partial I_i`, None if the strain
        energy function doesn't depend on the invariant (default is None).
    statevars : ndarray or None
        The updated state variables, None if the state variables are not changed
        (default is None).
    """

    dWdI1: np.ndarray = None
    dWdI2: np.ndarray = None
    dWdI3: np.ndarray = None
    statevars: np.ndarray = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InvariantsHessian:
    r"""The second partial derivatives of the strain energy function w.r.t. the
    invariants of the right Cauchy-Green deformation tensor.

    Attributes
    ----------
    d2WdI1dI1, d2WdI2dI2, d2WdI3dI3 : ndarray or None
        The second partial derivatives
        :math:`\partial^2 \psi / \partial I_i \partial I_i` (default is None).
    d2WdI1dI2, d2WdI2dI3, d2WdI1dI3 : ndarray or None
        The mixed second partial derivatives
        :math:`\partial^2 \psi / \partial I_i \partial I_j` (default is None).
    """

    d2WdI1dI1: np.ndarray = None
    d2WdI2dI2: np.ndarray = None
    d2WdI3dI3: np.ndarray = None
    d2WdI1dI2: np.ndarray = None
    d2WdI2dI3: np.ndarray = None
    d2WdI1dI3: np.ndarray = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StretchesGradient:
    r"""The partial derivatives of the strain energy function w.r.t. the principal
    stretches.

    Attributes
    ----------
    dWdλ : ndarray
        The partial derivatives :math:`\partial \psi / \partial \lambda_\alpha` of all
        three principal stretches.
    statevars : ndarray or None
        The updated state variables, None if the state variables are not changed
        (default is None).
    """

    dWdλ: np.ndarray
    statevars: np.ndarray = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StretchesHessian:
    r"""The second partial derivatives of the strain energy function w.r.t. the
    principal stretches.

    Attributes
    ----------
    d2Wdλ1dλ1, d2Wdλ2dλ2, d2Wdλ3dλ3 : ndarray or None
        The second partial derivatives
        :math:`\partial^2 \psi / \partial \lambda_\alpha \partial \lambda_\alpha`
        (default is None).
    d2Wdλ1dλ2, d2Wdλ2dλ3, d2Wdλ1dλ3 : ndarray or None
        The mixed second partial derivatives
        :math:`\partial^2 \psi / \partial \lambda_\alpha \partial \lambda_\beta`
        (default is None).
    """

    d2Wdλ1dλ1: np.ndarray = None
    d2Wdλ2dλ2: np.ndarray = None
    d2Wdλ3dλ3: np.ndarray = None
    d2Wdλ1dλ2: np.ndarray = None
    d2Wdλ2dλ3: np.ndarray = None
    d2Wdλ1dλ3: np.ndarray = None

    def asarray(self, shape, dtype=float):
        """Return the second partial derivatives as one array with the components
        ``11, 22, 33, 12, 23, 13`` along the first axis (``None`` becomes zero)."""

        out = np.zeros((6, *shape), dtype=dtype)
        values = [
            self.d2Wdλ1dλ1,
            self.d2Wdλ2dλ2,
            self.d2Wdλ3dλ3,
            self.d2Wdλ1dλ2,
            self.d2Wdλ2dλ3,
            self.d2Wdλ1dλ3,
        ]
        for a, value in enumerate(values):
            if value is not None:
                out[a] = np.broadcast_to(value, shape)

        return out


def _deprecated_tuple(kind):
    warnings.warn(
        f"Returning the {kind} of a material model as a tuple is deprecated and will "
        "be removed in a future release. Return a dataclass of "
        "`hyperelastic.models` instead, e.g. `InvariantsGradient(dWdI1=...)`.",
        DeprecationWarning,
        stacklevel=4,
    )


def _invariants_gradient(result, statevars):
    "Convert the gradient of an invariant-based model and fill the state variables."

    if not isinstance(result, InvariantsGradient):
        _deprecated_tuple("gradient")
        dWdI1, dWdI2, dWdI3, statevars_new = result
        result = InvariantsGradient(
            dWdI1=dWdI1, dWdI2=dWdI2, dWdI3=dWdI3, statevars=statevars_new
        )

    statevars_new = statevars if result.statevars is None else result.statevars
    return result, statevars_new


def _invariants_hessian(result, gradient):
    """Convert the hessian of an invariant-based model and check its consistency with
    the gradient."""

    if not isinstance(result, InvariantsHessian):
        _deprecated_tuple("hessian")
        names = ["d2WdI1dI1", "d2WdI2dI2", "d2WdI3dI3"]
        names += ["d2WdI1dI2", "d2WdI2dI3", "d2WdI1dI3"]
        result = InvariantsHessian(**dict(zip(names, result)))

    dependencies = {
        "dWdI1": ["d2WdI1dI1", "d2WdI1dI2", "d2WdI1dI3"],
        "dWdI2": ["d2WdI2dI2", "d2WdI1dI2", "d2WdI2dI3"],
        "dWdI3": ["d2WdI3dI3", "d2WdI2dI3", "d2WdI1dI3"],
    }

    for first, seconds in dependencies.items():
        if getattr(gradient, first) is None:
            given = [s for s in seconds if getattr(result, s) is not None]
            if given:
                raise ValueError(
                    f"The material model provides the second partial derivative(s) "
                    f"{', '.join(given)} but not the first partial derivative {first}. "
                    f"A strain energy function which depends on an invariant must "
                    f"provide its first partial derivative w.r.t. this invariant."
                )

    return result


def _stretches_gradient(result, statevars):
    "Convert the gradient of a stretch-based model and fill the state variables."

    if not isinstance(result, StretchesGradient):
        _deprecated_tuple("gradient")
        dWdλ, statevars_new = result
        result = StretchesGradient(dWdλ=dWdλ, statevars=statevars_new)

    statevars_new = statevars if result.statevars is None else result.statevars
    return np.asarray(result.dWdλ), statevars_new


def _stretches_hessian(result, shape, dtype=float):
    "Convert the hessian of a stretch-based model to an array of six components."

    if not isinstance(result, StretchesHessian):
        _deprecated_tuple("hessian")
        names = ["d2Wdλ1dλ1", "d2Wdλ2dλ2", "d2Wdλ3dλ3"]
        names += ["d2Wdλ1dλ2", "d2Wdλ2dλ3", "d2Wdλ1dλ3"]
        result = StretchesHessian(**dict(zip(names, result)))

    return result.asarray(shape, dtype=dtype)
