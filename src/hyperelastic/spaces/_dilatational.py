from dataclasses import dataclass

import numpy as np

from ..math import cdya, ddot, det, dya, eye, inv, trace
from ._space import Space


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

    The transformation of the stress and elasticity tensors for the variation and
    linearization of the virtual work of internal forces is given in the
    :class:`deformation space <.spaces.Deformation>`.

    """

    def __init__(self, material, parallel=False, finalize=True, force=None, area=0):
        self.material = material

        # initial variables for calling
        # ``self.gradient(self.x)`` and ``self.hessian(self.x)``
        self.x = [material.x[0], material.x[-1]]

        super().__init__(parallel=parallel, finalize=finalize, force=force, area=area)

    def kinematics(self, x):
        """The kinematics of the dilatational space.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        DilatationalKinematics
            The deformation gradient, the right Cauchy-Green deformation tensor, its
            third invariant, its inverse and its dilatational part.
        """

        F = x[0]
        C = self._right_cauchy_green(F)
        I3 = det(C)

        return DilatationalKinematics(
            F=F, C=C, I3=I3, invC=inv(C, determinant=I3), Co=I3 ** (1 / 3) * eye(C)
        )

    def _stress(self, k, dWodCo):
        """The scaled stress tensor of the dilatational space, its trace and the
        projected second Piola-Kirchhoff stress tensor."""

        Sb = 2 * k.I3 ** (1 / 3) * dWodCo
        tr_Sb = trace(Sb)
        S = tr_Sb / 3 * k.invC

        return Sb, tr_Sb, S

    def _gradient(self, x):
        k = self.kinematics(x)
        dWodCo, statevars_new, _ = self._material_derivatives(k.Co, x[-1])
        Sb, tr_Sb, S = self._stress(k, dWodCo)

        return [self.piola(F=k.F, S=S, detF=np.sqrt(k.I3)), statevars_new]

    def _hessian(self, x):
        k = self.kinematics(x)
        dWodCo, statevars_new, d2WodCodCo = self._material_derivatives(
            k.Co, x[-1], hessian=True
        )
        Sb, tr_Sb, S = self._stress(k, dWodCo)

        I = eye(k.C)
        C4b = 4 * k.I3 ** (2 / 3) * d2WodCodCo

        tr_C4b = ddot(ddot(I, C4b, mode=(2, 4)), I)
        I4 = cdya(k.invC, k.invC)

        C4 = (2 * tr_Sb + tr_C4b) * dya(k.invC, k.invC) / 9 - 2 / 3 * tr_Sb * I4

        return [self.piola(F=k.F, S=S, detF=np.sqrt(k.I3), C4=C4, invC=k.invC)]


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
