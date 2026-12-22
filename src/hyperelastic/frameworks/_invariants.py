from dataclasses import dataclass

import numpy as np

from ..math import cdya, ddot, det, dya, eye, inv, trace
from ..models._derivatives import _invariants_gradient, _invariants_hessian


class Invariants:
    r"""The Framework for a Total-Lagrangian invariant-based isotropic hyperelastic
    material formulation provides the material behaviour-independent parts for
    evaluating the second Piola-Kirchhoff stress tensor as well as its associated
    fourth-order elasticity tensor.

    The gradient as well as the hessian of the strain energy function are carried out
    w.r.t. the right Cauchy-Green deformation tensor. Hence, the work-conjugate stress
    tensor is one half of the second Piola-Kirchhoff stress tensor and the fourth-order
    elasticity tensor used here is a quarter of the Total-Lagrangian elasticity tensor.

    ..  math::

        \psi(\boldsymbol{C}) =
            \psi(I_1(\boldsymbol{C}), I_2(\boldsymbol{C}), I_3(\boldsymbol{C}))

    The first and second invariants of the left or right Cauchy-Green deformation tensor
    are identified as factors of their characteristic polynomial,

    ..  math::

        I_1 &= \text{tr}(\boldsymbol{C})

        I_2 &= \frac{1}{2}
            \left( \text{tr}(\boldsymbol{C})^2 - \text{tr}(\boldsymbol{C}^2) \right)

        I_3 &= \det(\boldsymbol{C})

    where the Cauchy-Green deformation tensors eliminate the rigid body rotations
    of the deformation gradient and serve as a quadratic change-of-length measure of
    the deformation.

    ..  math::

        \boldsymbol{C} &= \boldsymbol{F}^T \boldsymbol{F}

        \boldsymbol{b} &= \boldsymbol{F} \boldsymbol{F}^T

    The first partial derivatives of the strain energy function w.r.t. the invariants

    ..  math::

        \psi_{,1} &= \frac{\partial \psi}{\partial I_1}

        \psi_{,2} &= \frac{\partial \psi}{\partial I_2}

        \psi_{,3} &= \frac{\partial \psi}{\partial I_3}

    and the partial derivatives of the invariants w.r.t. the right Cauchy-Green
    deformation tensor are defined.

    ..  math::

        \frac{\partial I_1}{\partial \boldsymbol{C}} &= \boldsymbol{I}

        \frac{\partial I_2}{\partial \boldsymbol{C}} &=
            \left( I_1 \boldsymbol{I} - \boldsymbol{C} \right)

        \frac{\partial I_3}{\partial \boldsymbol{C}} &= I_3 \boldsymbol{C}^{-1}

    The second Piola-Kirchhoff stress tensor is formulated by the application of the
    chain rule.

    ..  math::

        \frac{\partial \psi}{\partial \boldsymbol{C}} =
            \frac{\partial \psi}{\partial I_1}
            \frac{\partial I_1}{\partial \boldsymbol{C}}
            + \frac{\partial \psi}{\partial I_2}
            \frac{\partial I_2}{\partial \boldsymbol{C}}
            + \frac{\partial \psi}{\partial I_3}
            \frac{\partial I_3}{\partial \boldsymbol{C}}

    Furthermore, the second partial derivatives of the elasticity tensor are carried
    out.

    ..  math::

        \frac{\partial^2 \psi}{\partial \boldsymbol{C}~\partial \boldsymbol{C}} &=
            \frac{\partial^2 \psi}{\partial I_1~\partial I_1}
            \left( \frac{\partial I_1}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_1}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial^2 \psi}{\partial I_2~\partial I_2}
            \left( \frac{\partial I_2}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_2}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial^2 \psi}{\partial I_3~\partial I_3}
            \left( \frac{\partial I_3}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_3}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial^2 \psi}{\partial I_1~\partial I_2}
            \left( \frac{\partial I_1}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_2}{\partial \boldsymbol{C}}
            + \frac{\partial I_2}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_1}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial^2 \psi}{\partial I_2~\partial I_3}
            \left( \frac{\partial I_2}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_3}{\partial \boldsymbol{C}}
            + \frac{\partial I_3}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_2}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial^2 \psi}{\partial I_1~\partial I_3}
            \left( \frac{\partial I_1}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_3}{\partial \boldsymbol{C}}
            + \frac{\partial I_3}{\partial \boldsymbol{C}} \otimes
            \frac{\partial I_1}{\partial \boldsymbol{C}} \right)

            &+ \frac{\partial \psi}{\partial I_1}
            \frac{\partial^2 I_1}{\partial \boldsymbol{C}~\partial \boldsymbol{C}}
            + \frac{\partial \psi}{\partial I_2}
            \frac{\partial^2 I_2}{\partial \boldsymbol{C}~\partial \boldsymbol{C}}
            + \frac{\partial \psi}{\partial I_3}
            \frac{\partial^2 I_3}{\partial \boldsymbol{C}~\partial \boldsymbol{C}}

    The only non material behaviour-related terms which are not already defined during
    stress evaluation are the second partial derivatives of the invariants w.r.t.
    the right Cauchy-Green deformation tensor.

    ..  math::

        \frac{\partial^2 I_1}{\partial \boldsymbol{C}~\partial \boldsymbol{C}} &=
            \mathbb{0}

        \frac{\partial^2 I_2}{\partial \boldsymbol{C}~\partial \boldsymbol{C}} &=
            \boldsymbol{I} \otimes \boldsymbol{I} - \boldsymbol{I} \odot \boldsymbol{I}

        \frac{\partial^2 I_3}{\partial \boldsymbol{C}~\partial \boldsymbol{C}} &=
            I_3 \left( \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}
                - \boldsymbol{C}^{-1} \odot \boldsymbol{C}^{-1}
            \right)

    """

    def __init__(self, material, nstatevars=0):
        """Initialize the Framework for an invariant-based isotropic hyperelastic
        material formulation."""

        self.material = material

        self.x = [np.eye(3), np.zeros(nstatevars)]

    def kinematics(self, C, statevars):
        """The kinematics of the invariant-based framework.

        Parameters
        ----------
        C : ndarray
            The right Cauchy-Green deformation tensor (reduced vector storage).
        statevars : ndarray
            The state variables.

        Returns
        -------
        :class:`InvariantsKinematics <.frameworks.InvariantsKinematics>`
            The invariants of the right Cauchy-Green deformation tensor and their
            partial derivatives w.r.t. the right Cauchy-Green deformation tensor.
        """

        I = eye(C)

        I1 = trace(C)
        I2 = (I1**2 - ddot(C, C)) / 2
        I3 = det(C)

        invC = inv(C, determinant=I3)

        return InvariantsKinematics(
            C=C,
            I=I,
            I1=I1,
            I2=I2,
            I3=I3,
            invC=invC,
            dI1dC=I,
            dI2dC=I1 * I - C,
            dI3dC=I3 * invC,
        )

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

        g, statevars_new = _invariants_gradient(
            self.material.gradient(k.I1, k.I2, k.I3, statevars), statevars
        )
        dWdI1, dWdI2, dWdI3 = g.dWdI1, g.dWdI2, g.dWdI3

        ntrax = len(C.shape[1:])
        dWdC = np.zeros((6, *np.ones(ntrax, dtype=int)), dtype=C.dtype)

        if dWdI1 is not None:
            dWdC = dWdC + dWdI1 * k.dI1dC

        if dWdI2 is not None:
            dWdC = dWdC + dWdI2 * k.dI2dC

        if dWdI3 is not None:
            dWdC = dWdC + dWdI3 * k.dI3dC

        if not hessian:
            return dWdC, statevars_new, None

        h = _invariants_hessian(
            self.material.hessian(k.I1, k.I2, k.I3, statevars), gradient=g
        )
        d2WdI1dI1, d2WdI2dI2, d2WdI3dI3 = h.d2WdI1dI1, h.d2WdI2dI2, h.d2WdI3dI3
        d2WdI1dI2, d2WdI2dI3, d2WdI1dI3 = h.d2WdI1dI2, h.d2WdI2dI3, h.d2WdI1dI3

        dI1dC, dI2dC, dI3dC = k.dI1dC, k.dI2dC, k.dI3dC
        d2WdCdC = np.zeros((6, 6, *np.ones(ntrax, dtype=int)), dtype=C.dtype)

        # the second partial derivative of the first invariant is zero

        if dWdI2 is not None:
            d2I2dCdC = dya(k.I, k.I) - cdya(k.I, k.I)
            d2WdCdC = d2WdCdC + dWdI2 * d2I2dCdC

        if dWdI3 is not None:
            d2I3dCdC = k.I3 * (dya(k.invC, k.invC) - cdya(k.invC, k.invC))
            d2WdCdC = d2WdCdC + dWdI3 * d2I3dCdC

        if d2WdI1dI1 is not None:
            d2WdCdC = d2WdCdC + d2WdI1dI1 * dya(dI1dC, dI1dC)

        if d2WdI2dI2 is not None:
            d2WdCdC = d2WdCdC + d2WdI2dI2 * dya(dI2dC, dI2dC)

        if d2WdI3dI3 is not None:
            d2WdCdC = d2WdCdC + d2WdI3dI3 * dya(dI3dC, dI3dC)

        if d2WdI1dI2 is not None:
            d2WdCdC = d2WdCdC + d2WdI1dI2 * (dya(dI1dC, dI2dC) + dya(dI2dC, dI1dC))

        if d2WdI2dI3 is not None:
            d2WdCdC = d2WdCdC + d2WdI2dI3 * (dya(dI2dC, dI3dC) + dya(dI3dC, dI2dC))

        if d2WdI1dI3 is not None:
            d2WdCdC = d2WdCdC + d2WdI1dI3 * (dya(dI1dC, dI3dC) + dya(dI3dC, dI1dC))

        return dWdC, statevars_new, d2WdCdC

    def _evaluate_dilatational(self, J, statevars, hessian=False):
        """Evaluate the first and, optionally, the second derivative of the strain
        energy function w.r.t. the volume ratio for a dilatational deformation.

        The invariants of ``C = J^(2/3) I`` are scalar functions of ``j = J^(2/3)``, i.e.
        ``I1 = 3 j``, ``I2 = 3 j^2`` and ``I3 = j^3``.

        Returns
        -------
        tuple
            The first derivative, the new state variables and the second derivative (None
            if ``hessian=False``).
        """

        j = np.cbrt(J) ** 2
        invariants = 3 * j, 3 * j**2, j**3
        dIdj = 3, 6 * j, 3 * j**2

        g, statevars_new = _invariants_gradient(
            self.material.gradient(*invariants, statevars), statevars
        )
        dWdI = g.dWdI1, g.dWdI2, g.dWdI3

        dWdj = np.zeros_like(J)
        for a in range(3):
            if dWdI[a] is not None:
                dWdj = dWdj + dWdI[a] * dIdj[a]

        djdJ = 2 * j / (3 * J)
        dWdJ = dWdj * djdJ

        if not hessian:
            return dWdJ, statevars_new, None

        h = _invariants_hessian(
            self.material.hessian(*invariants, statevars), gradient=g
        )

        d2Wdjdj = np.zeros_like(J)

        # the second derivative of the first invariant is zero
        if dWdI[1] is not None:
            d2Wdjdj = d2Wdjdj + 6 * dWdI[1]

        if dWdI[2] is not None:
            d2Wdjdj = d2Wdjdj + 6 * j * dWdI[2]

        for a, b, d2WdIdI in [
            (0, 0, h.d2WdI1dI1),
            (1, 1, h.d2WdI2dI2),
            (2, 2, h.d2WdI3dI3),
            (0, 1, h.d2WdI1dI2),
            (1, 2, h.d2WdI2dI3),
            (0, 2, h.d2WdI1dI3),
        ]:
            if d2WdIdI is not None:
                factor = 1 if a == b else 2
                d2Wdjdj = d2Wdjdj + factor * d2WdIdI * dIdj[a] * dIdj[b]

        # d2jdJdJ = -djdJ / (3 J)
        return dWdJ, statevars_new, d2Wdjdj * djdJ**2 - dWdJ / (3 * J)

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


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class InvariantsKinematics:
    """The kinematics of the invariant-based framework.

    Attributes
    ----------
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    I : ndarray
        The identity tensor (reduced vector storage).
    I1, I2, I3 : ndarray
        The first, second and third invariant of the right Cauchy-Green deformation
        tensor.
    invC : ndarray
        The inverse of the right Cauchy-Green deformation tensor.
    dI1dC, dI2dC, dI3dC : ndarray
        The partial derivatives of the invariants w.r.t. the right Cauchy-Green
        deformation tensor.
    """

    C: np.ndarray
    I: np.ndarray
    I1: np.ndarray
    I2: np.ndarray
    I3: np.ndarray
    invC: np.ndarray
    dI1dC: np.ndarray
    dI2dC: np.ndarray
    dI3dC: np.ndarray
