from dataclasses import dataclass

import numpy as np

from ..math import eigh
from ..models._derivatives import _stretches_gradient, _stretches_hessian


class Stretches:
    r"""The Framework for a Total-Lagrangian stretch-based isotropic hyperelastic
    material formulation provides the material behaviour-independent parts for
    evaluating the second Piola-Kirchhoff stress tensor as well as its associated
    fourth-order elasticity tensor.

    The gradient as well as the hessian of the strain energy function are carried out
    w.r.t. the right Cauchy-Green deformation tensor. Hence, the work-conjugate stress
    tensor is one half of the second Piola-Kirchhoff stress tensor and the fourth-order
    elasticity tensor used here is a quarter of the Total-Lagrangian elasticity tensor.

    ..  math::

        \psi(\boldsymbol{C}) = \psi(\lambda_\alpha(\boldsymbol{C}))

    The principal stretches (the square roots of the eigenvalues) of the left or right
    Cauchy-Green deformation tensor are obtained by the solution of the eigenvalue
    problem,

    ..  math::

        \left( \boldsymbol{C} - \lambda^2_\alpha \boldsymbol{I} \right)
            \boldsymbol{N}_\alpha = \boldsymbol{0}

    where the Cauchy-Green deformation tensors eliminate the rigid body rotations
    of the deformation gradient and serve as a quadratic change-of-length measure of
    the deformation.

    ..  math::

        \boldsymbol{C} &= \boldsymbol{F}^T \boldsymbol{F}

        \boldsymbol{b} &= \boldsymbol{F} \boldsymbol{F}^T

    The first partial derivative of the strain energy function w.r.t. a principal
    stretch

    ..  math::

        \psi_{,\alpha} = \frac{\partial \psi}{\partial \lambda_\alpha}

    and the partial derivative of a principal stretch w.r.t. the right Cauchy-Green
    deformation tensor is defined

    ..  math::

        \frac{\partial \lambda_\alpha}{\partial \boldsymbol{C}} =
            \frac{\partial (\lambda^2_\alpha)^{1/2}}{\partial \boldsymbol{C}} =
            \frac{1}{2 \lambda_\alpha} \boldsymbol{M}_\alpha

    with the eigenbase as the dyadic (outer vector) product of eigenvectors.

    ..  math::

        \boldsymbol{M}_\alpha = \boldsymbol{N}_\alpha \otimes \boldsymbol{N}_\alpha

    The partial derivatives of the strain energy function w.r.t. the squared principal
    stretches are related to the derivatives w.r.t. the principal stretches.

    ..  math::

        \frac{\partial \psi}{\partial \lambda^2_\alpha} &=
            \frac{1}{2 \lambda_\alpha} \frac{\partial \psi}{\partial \lambda_\alpha}

        \frac{\partial^2 \psi}{\partial \lambda^2_\alpha~\partial \lambda^2_\beta} &=
            \frac{1}{4 \lambda_\alpha \lambda_\beta}
            \frac{\partial^2 \psi}{\partial \lambda_\alpha~\partial \lambda_\beta}
            - \frac{\delta_{\alpha\beta}}{4 \lambda^3_\alpha}
            \frac{\partial \psi}{\partial \lambda_\alpha}

    The second Piola-Kirchhoff stress tensor is formulated by the application of the
    chain rule and a sum of all principal stretch contributions.

    ..  math::

        \frac{\partial \psi}{\partial \boldsymbol{C}} &=
            \sum_\alpha \frac{\partial \psi}{\partial \lambda^2_\alpha}
                \boldsymbol{M}_\alpha

        \boldsymbol{S} &= 2 \frac{\partial \psi}{\partial \boldsymbol{C}}

    Furthermore, the second partial derivatives of the strain energy function
    are carried out.

    ..  math::

        \frac{\partial^2 \psi}{\partial \boldsymbol{C}~\partial \boldsymbol{C}} &=
            \sum_\alpha \sum_\beta \frac{\partial^2 \psi}
            {\partial \lambda^2_\alpha~\partial \lambda^2_\beta}
            \boldsymbol{M}_\alpha \otimes \boldsymbol{M}_\beta

            &+ \sum_\alpha \sum_{\beta \ne \alpha} \frac{
                \frac{\partial \psi}{\partial \lambda^2_\alpha} -
                \frac{\partial \psi}{\partial \lambda^2_\beta}
            }{\lambda^2_\alpha - \lambda^2_\beta}
            \boldsymbol{M}_\alpha \odot \boldsymbol{M}_\beta

    ..  math::

        \mathbb{C} = 4 \frac{\partial^2 \psi}
            {\partial \boldsymbol{C}~\partial \boldsymbol{C}}

    The symmetric dyadic products of two different eigenvectors

    ..  math::

        \boldsymbol{G}_{\alpha\beta} = \frac{1}{2} \left(
            \boldsymbol{N}_\alpha \otimes \boldsymbol{N}_\beta
            + \boldsymbol{N}_\beta \otimes \boldsymbol{N}_\alpha
        \right)

    simplify the second sum, because the contributions of a pair of eigenbases are
    reduced to one dyadic product [ConnollyMackenzieGorash2019]_.

    ..  math::

        \boldsymbol{M}_\alpha \odot \boldsymbol{M}_\beta
            + \boldsymbol{M}_\beta \odot \boldsymbol{M}_\alpha =
            2~\boldsymbol{G}_{\alpha\beta} \otimes \boldsymbol{G}_{\alpha\beta}

    This representation of the elasticity tensor in principal axes is based on
    [ChadwickOgden1971]_, see also [SimoTaylor1991]_ and [Miehe1998]_ for the numerical
    implementation. In case of repeated equal principal stretches, the rule of
    d'Hospital is applied.

    ..  math::

        \lim_{\lambda^2_\beta \rightarrow \lambda^2_\alpha} \left(
                \frac{\frac{\partial \psi}{\partial \lambda^2_\alpha} -
                    \frac{\partial \psi}{\partial \lambda^2_\beta}
                }{\lambda^2_\alpha - \lambda^2_\beta}
            \right) = \left(
            - \frac{\partial^2 \psi}{\partial \lambda^2_\alpha~\partial \lambda^2_\beta}
            + \frac{\partial^2 \psi}{\partial \lambda^2_\beta~\partial \lambda^2_\beta}
        \right)

    """

    def __init__(self, material, nstatevars=0):
        """Initialize the Framework for a stretch-based isotropic hyperelastic
        material formulation."""

        self.material = material

        self.x = [np.eye(3), np.zeros(nstatevars)]

    def kinematics(self, C, statevars):
        """The kinematics of the stretch-based framework.

        Parameters
        ----------
        C : ndarray
            The right Cauchy-Green deformation tensor (reduced vector storage).
        statevars : ndarray
            The state variables.

        Returns
        -------
        :class:`StretchesKinematics <.frameworks.StretchesKinematics>`
            The principal stretches and the eigenvectors and -bases of the right
            Cauchy-Green deformation tensor.
        """

        λ, N = eigh(C, fun=np.sqrt, bases=False)
        return StretchesKinematics(C=C, λ=λ, N=N, M=_symmetric_dya(N, N))

    def _stretch_derivatives(self, k, statevars, hessian=False):
        """The partial derivatives of the strain energy function w.r.t. the principal
        stretches.

        Returns
        -------
        tuple
            The gradient, the new state variables and the hessian with the components
            ``11, 22, 33, 12, 23, 13`` (None if ``hessian=False``).
        """

        dWdλ, statevars_new = _stretches_gradient(
            self.material.gradient(k.λ, statevars), statevars
        )

        if not hessian:
            return dWdλ, statevars_new, None

        d2Wdλdλ = _stretches_hessian(
            self.material.hessian(k.λ, statevars),
            shape=k.λ[0].shape,
            dtype=k.λ.dtype,
        )

        return dWdλ, statevars_new, d2Wdλdλ

    def _evaluate(self, C, statevars, hessian=False):
        """Evaluate the gradient and, optionally, the hessian of the strain energy
        function w.r.t. the right Cauchy-Green deformation tensor.

        Returns
        -------
        tuple
            The gradient, the new state variables and the hessian (None if
            ``hessian=False``).
        """

        k = self.kinematics(C, statevars)
        dWdλ, statevars_new, d2Wdλdλ = self._stretch_derivatives(
            k, statevars, hessian=hessian
        )

        λ = k.λ
        M = k.M

        dWdλC = dWdλ / (2 * λ)
        dWdC = np.einsum("a...,ai...->i...", dWdλC, M)

        if not hessian:
            return dWdC, statevars_new, None

        a = [0, 1, 2, 0, 1, 0]
        b = [0, 1, 2, 1, 2, 2]

        d2WdλC2 = d2Wdλdλ / (4 * λ[a] * λ[b])
        d2WdλC2[:3] -= dWdλC / (2 * λ**2)

        # difference quotients of the pairs (α, β) = (1, 2), (2, 3), (1, 3), with the
        # limit for (nearly) equal principal stretches
        α, β = a[3:], b[3:]
        Δλ2 = λ[α] ** 2 - λ[β] ** 2
        # the errors of the difference quotient (loss of significance) and of the limit
        # are of the same order for this tolerance
        equal = np.abs(Δλ2) <= np.sqrt(np.finfo(λ.dtype).eps)
        f = np.where(
            equal,
            d2WdλC2[β] - d2WdλC2[3:],
            (dWdλC[α] - dWdλC[β]) / np.where(equal, 1, Δλ2),
        )

        # 3x3 matrix of the second derivatives w.r.t. the squared principal stretches
        d2W = d2WdλC2[[[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
        G = _symmetric_dya(k.N[α], k.N[β])

        d2WdCdC = np.einsum(
            "ai...,aj...->ij...",
            np.concatenate([M, G]),
            np.concatenate(
                [np.einsum("ab...,bj...->aj...", d2W, M), 2 * f[:, None] * G]
            ),
        )

        return dWdC, statevars_new, d2WdCdC

    def _stretches_kinematics(self, k):
        "Extend the kinematics by quantities which only depend on the stretches."
        return k

    def _evaluate_dilatational(self, J, statevars, hessian=False):
        """Evaluate the first and, optionally, the second derivative of the strain
        energy function w.r.t. the volume ratio for a dilatational deformation, i.e. for
        equal principal stretches ``λ = J^(1/3)``.

        Returns
        -------
        tuple
            The first derivative, the new state variables and the second derivative (None
            if ``hessian=False``).
        """

        λ = np.cbrt(J)
        k = self._stretches_kinematics(
            StretchesKinematics(C=None, λ=np.stack([λ, λ, λ]), N=None, M=None)
        )
        dWdλ, statevars_new, d2Wdλdλ = self._stretch_derivatives(
            k, statevars, hessian=hessian
        )

        dλdJ = λ / (3 * J)
        dWdJ = np.sum(dWdλ, axis=0) * dλdJ

        if not hessian:
            return dWdJ, statevars_new, None

        # the sum of all nine components
        d2W = np.sum(d2Wdλdλ[:3], axis=0) + 2 * np.sum(d2Wdλdλ[3:], axis=0)

        # d2λdJdJ = -2 dλdJ / (3 J)
        return dWdJ, statevars_new, d2W * dλdJ**2 - 2 * dWdJ / (3 * J)

    def gradient(self, C, statevars):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the right Cauchy-Green deformation tensor (one half of the second Piola
        Kirchhoff stress tensor)."""

        dWdC, statevars_new, _ = self._evaluate(C, statevars)
        return dWdC, statevars_new

    def hessian(self, C, statevars):
        """The hessian as the second partial derivatives of the strain energy function
        w.r.t. the right Cauchy-Green deformation tensor (a quarter of the Lagrangian
        fourth-order elasticity tensor associated to the second Piola-Kirchhoff stress
        tensor)."""

        return self._evaluate(C, statevars, hessian=True)[2]


def _symmetric_dya(A, B):
    """The symmetric parts of the dyadic products of the vectors ``A[a]`` and ``B[a]``
    in reduced vector storage."""

    i = [0, 1, 2, 0, 1, 0]
    j = [0, 1, 2, 1, 2, 2]

    return (A[:, i] * B[:, j] + A[:, j] * B[:, i]) / 2


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StretchesKinematics:
    """The kinematics of the stretch-based framework.

    Attributes
    ----------
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    λ : ndarray
        The principal stretches.
    N : ndarray
        The normalized eigenvectors of the right Cauchy-Green deformation tensor. The
        first axis refers to the principal stretches.
    M : ndarray
        The eigenbases (dyadic products of the eigenvectors) of the right Cauchy-Green
        deformation tensor (reduced vector storage).
    """

    C: np.ndarray
    λ: np.ndarray
    N: np.ndarray
    M: np.ndarray
