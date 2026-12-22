r"""Generalized strain measures as functions of the principal stretches, which are used
as arguments of the
:class:`GeneralizedInvariants <.frameworks.GeneralizedInvariants>` framework.

They belong to the material models because the choice of the strain measure (and its
exponent) is a part of the constitutive formulation: the same invariant-based model,
e.g. :class:`ThirdOrderDeformation <.models.invariants.ThirdOrderDeformation>`, is a
different material formulation for each strain measure.

Each function returns the strain measure :math:`E(\lambda)` with its first and second
derivatives w.r.t. the stretch and the same quantities at the undeformed state for the
reference exponent :math:`k=2`, which are used to normalize the generalized invariants.
"""

import numpy as np


def strain(stretch, exponent):
    r"""Seth-Hill strain [Hill1968]_ as a function of the stretch, with its first and
    second derivatives.

    ..  math::

        E(\lambda) &= \frac{1}{k} \left( \lambda^k - 1 \right)

        E'(\lambda) &= \lambda^{k-1}

        E''(\lambda) &= (k - 1) \lambda^{k-2}

    The limit :math:`k \rightarrow 0` is the logarithmic (Hencky) strain
    :math:`E(\lambda) = \ln \lambda`.

    Parameters
    ----------
    stretch : ndarray
        The principal stretches.
    exponent : float
        The strain exponent :math:`k`. The logarithmic strain is used for zero.

    Returns
    -------
    tuple of ndarray and float
        The strain, its first and second derivatives w.r.t. the stretch and the strain
        with its first and second derivatives at :math:`\lambda=1` for the reference
        exponent :math:`k=2` (Green-Lagrange strain).
    """

    k = exponent
    λ = stretch

    E = lambda λ, k: (λ**k - 1) / k if k != 0 else np.log(λ)
    dEdλ = lambda λ, k: λ ** (k - 1)
    d2Edλdλ = lambda λ, k: (k - 1) * λ ** (k - 2)

    E0 = E(λ=1, k=2)
    dEdλ0 = dEdλ(λ=1, k=2)
    d2Edλdλ0 = d2Edλdλ(λ=1, k=2)

    return E(λ, k), dEdλ(λ, k), d2Edλdλ(λ, k), E0, dEdλ0, d2Edλdλ0


def deformation(stretch, exponent):
    r"""Generalized deformation as a function of the stretch, with its first and
    second derivatives.

    ..  math::

        C(\lambda) &= \lambda^k

        C'(\lambda) &= k \lambda^{k-1}

        C''(\lambda) &= k (k - 1) \lambda^{k-2}

    Parameters
    ----------
    stretch : ndarray
        The principal stretches.
    exponent : float
        The exponent :math:`k`. The deformation is constant for zero, but the normalized
        invariants of the
        :class:`GeneralizedInvariants <.frameworks.GeneralizedInvariants>` framework have
        a finite limit.

    Returns
    -------
    tuple of ndarray and float
        The deformation, its first and second derivatives w.r.t. the stretch and the
        deformation with its first and second derivatives at :math:`\lambda=1` for the
        reference exponent :math:`k=2` (right Cauchy-Green deformation).
    """

    k = exponent
    λ = stretch

    Ck = lambda λ, k: λ**k
    dCkdλ = lambda λ, k: k * λ ** (k - 1)
    d2Ckdλdλ = lambda λ, k: k * (k - 1) * λ ** (k - 2)

    C0 = Ck(λ=1, k=2)
    dCdλ0 = dCkdλ(λ=1, k=2)
    d2Cdλdλ0 = d2Ckdλdλ(λ=1, k=2)

    return Ck(λ, k), dCkdλ(λ, k), d2Ckdλdλ(λ, k), C0, dCdλ0, d2Cdλdλ0
