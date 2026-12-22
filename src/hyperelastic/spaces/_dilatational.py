from dataclasses import dataclass

import numpy as np

from ..math import cdya, ddot, det, dya, eye, inv, trace
from ._space import Space, _determinant, _initial, _material_derivatives


class Dilatational(Space):
    r"""The dilatational (part of the deformation) space is a partial deformation with a
    pure change of volume. It is the counterpart of the
    :class:`distortional space <.spaces.Distortional>` in the multiplicative split of the
    deformation gradient [Flory1961]_.

    ..  math::

        \boldsymbol{F} = \overset{\circ}{\boldsymbol{F}} \hat{\boldsymbol{F}} =
            \hat{\boldsymbol{F}} \overset{\circ}{\boldsymbol{F}}

    This class takes a Total-Lagrange material formulation and applies it only on the
    dilatational space.

    ..  math::

        \overset{\circ}{\psi} =
            \psi(\overset{\circ}{\boldsymbol{C}}(\boldsymbol{F}))

    The dilatational part of the right Cauchy-Green deformation tensor is evaluated by
    the help of its third invariant (the determinant). It is a spherical tensor with the
    determinant of the right Cauchy-Green deformation tensor.

    ..  math::

        \overset{\circ}{\boldsymbol{C}} = I_3^{1/3} \boldsymbol{1}

    The partial derivative of the dilatational part of the right Cauchy-Green
    deformation tensor w.r.t. the right Cauchy-Green deformation tensor

    ..  math::

        \frac{\partial \overset{\circ}{\boldsymbol{C}}}{\partial \boldsymbol{C}} =
            \frac{1}{3} I_3^{1/3} \boldsymbol{1} \otimes \boldsymbol{C}^{-1}

    is used to perform the dilatational space projection of the second Piola-Kirchhoff
    stress tensor. The result is a **physically** hydrostatic stress tensor. The stress
    tensor in the dilatational space, scaled by :math:`I_3^{1/3}`, is denoted by an
    overset bar.

    ..  math::

        \overset{\circ}{\boldsymbol{S}} &= \frac{\partial \overset{\circ}{\psi}}
            {\partial \frac{1}{2}\overset{\circ}{\boldsymbol{C}}}

        \bar{\boldsymbol{S}} &= I_3^{1/3} \overset{\circ}{\boldsymbol{S}}

        \boldsymbol{S} &= \frac{\text{tr}(\bar{\boldsymbol{S}})}{3} \boldsymbol{C}^{-1}

    The fourth-order Total-Lagrangian elasticity tensor is obtained by the second partial
    derivative of the strain energy function w.r.t. the Green-Lagrange strain tensor.

    ..  math::

        \overset{\circ}{\mathbb{C}} &= \frac{\partial^2 \overset{\circ}{\psi}}
            {\partial \frac{1}{2}\overset{\circ}{\boldsymbol{C}}~
            \partial \frac{1}{2}\overset{\circ}{\boldsymbol{C}}}

        \bar{\mathbb{C}} &= I_3^{2/3} \overset{\circ}{\mathbb{C}}

        \mathbb{C} &= \frac{1}{9} \left(
                2~\text{tr}(\bar{\boldsymbol{S}})
                + \boldsymbol{1} : \bar{\mathbb{C}} : \boldsymbol{1}
            \right) \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}
            - \frac{2}{3} \text{tr}(\bar{\boldsymbol{S}})~
            \boldsymbol{C}^{-1} \odot \boldsymbol{C}^{-1}

    The dilatational part of the right Cauchy-Green deformation tensor only depends on
    the volume ratio :math:`J = \sqrt{I_3}`. Hence, each material formulation is a scalar
    function :math:`U(J)` in the dilatational space. This is used for the evaluation of
    the frameworks, because no fourth-order tensors are required for the derivatives of
    :math:`U(J)`.

    ..  math::

        \boldsymbol{S} &= J U' \boldsymbol{C}^{-1}

        \mathbb{C} &= \left( J U' + J^2 U'' \right)
            \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}
            - 2 J U' ~\boldsymbol{C}^{-1} \odot \boldsymbol{C}^{-1}

    Instead of a framework, a volumetric model :math:`U(J)` may be used directly, e.g.
    :class:`Linear <.models.volumetric.Linear>` or any other object with the
    methods ``dUdJ(J)`` and ``d2UdJdJ(J)``. Then, the volume ratio
    :math:`J = \det(\boldsymbol{F})` is evaluated with its sign.

    The transformation of the stress and elasticity tensors for the variation and
    linearization of the virtual work of internal forces is given in the
    :class:`deformation space <.spaces.Deformation>`.

    """

    def __init__(self, material, parallel=False, finalize=True, force=None, area=0):
        self.material = material

        # initial variables for calling
        # ``self.gradient(self.x)`` and ``self.hessian(self.x)``
        x = _initial(material)
        self.x = [x[0], x[-1]]

        super().__init__(parallel=parallel, finalize=finalize, force=force, area=area)

    def kinematics(self, x):
        """The kinematics of the dilatational space.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        :class:`DilatationalKinematics <.spaces.DilatationalKinematics>`
            The deformation gradient, the right Cauchy-Green deformation tensor, its
            third invariant, its inverse and its dilatational part.
        """

        F = x[0]
        C = self._right_cauchy_green(F)
        I3 = det(C)

        return DilatationalKinematics(
            F=F, C=C, I3=I3, invC=inv(C, determinant=I3), Co=I3 ** (1 / 3) * eye(C)
        )

    def _gradient(self, x):
        k = self.kinematics(x)
        JdU, statevars_new, _ = dilatational_derivatives(self.material, k, x[-1])

        S = JdU * k.invC

        return [self.piola(F=k.F, S=S), statevars_new]

    def _hessian(self, x):
        k = self.kinematics(x)
        JdU, statevars_new, J2d2U = dilatational_derivatives(
            self.material, k, x[-1], hessian=True
        )

        S = JdU * k.invC
        C4 = (JdU + J2d2U) * dya(k.invC, k.invC) - 2 * JdU * cdya(k.invC, k.invC)

        return [self.piola(F=k.F, S=S, C4=C4, invC=k.invC)]


def dilatational_derivatives(material, k, statevars, hessian=False):
    """Evaluate the first and second derivatives of the strain energy function w.r.t. the
    volume ratio ``J`` in the dilatational space.

    Parameters
    ----------
    material : object
        A volumetric model ``U(J)``, a framework or another Total-Lagrange material
        formulation.
    k : DilatationalKinematics or DecoupledKinematics
        The kinematics. Only ``F``, ``C`` and its third invariant are used.
    statevars : ndarray
        The state variables.
    hessian : bool, optional
        Evaluate the second derivative (default is False).

    Returns
    -------
    tuple
        The first derivative multiplied by ``J``, the new state variables and the second
        derivative multiplied by ``J**2`` (None if ``hessian=False``).
    """

    if hasattr(material, "dUdJ"):
        # the sign of the volume ratio is lost in the right Cauchy-Green deformation
        # tensor
        J = _determinant(k.F)
        statevars_new = statevars
        JdU = J * material.dUdJ(J)
        J2d2U = J**2 * material.d2UdJdJ(J) if hessian else None

    elif hasattr(material, "_evaluate_dilatational"):
        J = np.sqrt(k.I3)
        dUdJ, statevars_new, d2UdJdJ = material._evaluate_dilatational(
            J, statevars, hessian=hessian
        )
        JdU = J * dUdJ
        J2d2U = J**2 * d2UdJdJ if hessian else None

    else:
        # fallback for materials which only provide the derivatives w.r.t. C
        I = eye(k.C)
        dWodCo, statevars_new, d2WodCodCo = _material_derivatives(
            material, k.I3 ** (1 / 3) * I, statevars, hessian=hessian
        )
        JdU = 2 / 3 * k.I3 ** (1 / 3) * trace(dWodCo)
        J2d2U = None

        if hessian:
            C4b = 4 * k.I3 ** (2 / 3) * d2WodCodCo
            J2d2U = ddot(ddot(I, C4b, mode=(2, 4)), I) / 9 - JdU / 3

    # preserve the dtype, e.g. for material parameters in double-precision
    JdU = JdU.astype(k.C.dtype, copy=False)

    if hessian:
        J2d2U = J2d2U.astype(k.C.dtype, copy=False)

    return JdU, statevars_new, J2d2U


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DilatationalKinematics:
    """The kinematics of the dilatational space.

    Attributes
    ----------
    F : ndarray
        The deformation gradient.
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    I3 : ndarray
        The third invariant (the determinant) of the right Cauchy-Green deformation
        tensor.
    invC : ndarray
        The inverse of the right Cauchy-Green deformation tensor.
    Co : ndarray
        The dilatational part of the right Cauchy-Green deformation tensor.
    """

    F: np.ndarray
    C: np.ndarray
    I3: np.ndarray
    invC: np.ndarray
    Co: np.ndarray
