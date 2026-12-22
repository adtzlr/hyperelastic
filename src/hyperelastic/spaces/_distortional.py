from dataclasses import dataclass

import numpy as np

from ..math import cdya, ddot, det, dya, inv
from ._space import Space, _material_derivatives


class Distortional(Space):
    r"""The distortional (part of the deformation) space is a partial deformation with
    constant volume. For a given deformation map :math:`\boldsymbol{x}(\boldsymbol{X})`
    and its deformation gradient :math:`\boldsymbol{F}`, the distortional part of the
    deformation gradient :math:`\hat{\boldsymbol{F}}` is obtained by a multiplicative
    (consecutive) split into a volume-changing (dilatational) and a constant-volume
    (distortional) part of the deformation gradient. Due to the fact that the
    dilatational part is proportional to the unit tensor, the order of these partial
    deformations is not unique.

    ..  math::

        \boldsymbol{F} = \overset{\circ}{\boldsymbol{F}} \hat{\boldsymbol{F}} =
            \hat{\boldsymbol{F}} \overset{\circ}{\boldsymbol{F}}

    See [Flory1961]_ for this split and [SimoTaylorPister1985]_ for its application in the
    finite element method.

    This class takes a Total-Lagrange material formulation and applies it only on the
    distortional space.

    ..  math::

        \hat{\psi} = \psi(\hat{\boldsymbol{C}}(\boldsymbol{F}))

    The distortional (unimodular) part of the right Cauchy-Green deformation tensor is
    evaluated by the help of its third invariant (the determinant). The determinant of
    a distortional (an unimodular) tensor equals to one.

    ..  math::

        \hat{\boldsymbol{C}} = I_3^{-1/3} \boldsymbol{C}

    The gradient of the strain energy function is carried out w.r.t. the Green Lagrange
    strain tensor. Hence, the work-conjugate stress tensor used in this space
    projection refers to the second Piola-Kirchhoff stress tensor.

    ..  math::

        \boldsymbol{S}' = \frac{\partial \hat{\psi}}{\partial \frac{1}{2}\boldsymbol{C}}

    The distortional space projection leads to a **physically** deviatoric second
    Piola-Kirchhoff stress tensor, evaluated by the application of the chain rule.

    ..  math::

        \hat{\boldsymbol{S}} = \frac{\partial \hat{\psi}}
            {\partial \frac{1}{2}\hat{\boldsymbol{C}}}

    The (**physically**) deviatoric projection is obtained by the partial derivative of
    the distortional part of the right Cauchy-Green deformation tensor w.r.t. the right
    Cauchy-Green deformation tensor.

    ..  math::

        \frac{\partial \hat{\boldsymbol{C}}}{\partial \boldsymbol{C}} =
            \frac{\partial I_3^{-1/3} \boldsymbol{C}}{\partial \boldsymbol{C}} =
            I_3^{-1/3} \left( \boldsymbol{1} \odot \boldsymbol{1}
            - \frac{1}{3} \boldsymbol{C} \otimes \boldsymbol{C}^{-1} \right)

    This partial derivative is used to perform the distortional space projection of the
    second Piola-Kirchhoff stress tensor. Instead of asserting the determinant-scaling
    to the fourth-order projection tensor, this factor is combined with the second
    Piola-Kirchhoff stress tensor in the distortional space. Hence, the stress tensor in
    the distortional space, scaled by :math:`I_3^{-1/3}`, is introduced as a new
    (frequently re-used) variable, denoted by an overset bar.

    ..  math::

        \boldsymbol{S}' &= \mathbb{P} : \bar{\boldsymbol{S}}

        \bar{\boldsymbol{S}} &= I_3^{-1/3} \hat{\boldsymbol{S}}

        \mathbb{P} &= \boldsymbol{1} \odot \boldsymbol{1}
            - \frac{1}{3} \boldsymbol{C}^{-1} \otimes \boldsymbol{C}

    The evaluation of the double-dot product for the distortional space projection leads
    to the mathematical deviator of the product between the scaled distortional space
    stress tensor and the right Cauchy-Green deformation tensor, right multiplied by the
    inverse of the right Cauchy-Green deformation tensor.

    ..  math::

        \boldsymbol{S}' = \bar{\boldsymbol{S}}
            - \frac{\bar{\boldsymbol{S}}:\boldsymbol{C}}{3} \boldsymbol{C}^{-1}
            = \text{dev}(\bar{\boldsymbol{S}} \boldsymbol{C}) \boldsymbol{C}^{-1}

    The hessian of the strain energy function is carried out w.r.t. the Green-Lagrange
    strain tensor. Hence, the work-conjugate elasticity tensor used in this space
    projection refers to the fourth-order Total-Lagrangian elasticity tensor.

    ..  math::

        \mathbb{C}' = \frac{\partial^2 \hat{\psi}}{\partial \frac{1}{2}\boldsymbol{C}~
            \partial \frac{1}{2}\boldsymbol{C}}

    The evaluation of this second partial derivative leads to the elasticity tensor of
    the distortional space projection. The remaining determinant scaling terms of the
    projection tensor are included in the determinant-modified fourth-order elasticity
    tensor, denoted with an overset bar.

    See [Holzapfel2000]_ for the Total-Lagrange formulation and [Miehe1994]_ for the
    corresponding Eulerian formulation.

    ..  math::

        \mathbb{C}' = \mathbb{P} : \bar{\mathbb{C}} : \mathbb{P}^T + \frac{2}{3} \left(
            \left( \bar{\boldsymbol{S}}:\boldsymbol{C} \right)
            \boldsymbol{C}^{-1} \odot \boldsymbol{C}^{-1}
            - \bar{\boldsymbol{S}} \otimes \boldsymbol{C}^{-1}
            - \boldsymbol{C}^{-1} \otimes \bar{\boldsymbol{S}}
            + \frac{1}{3} \left( \bar{\boldsymbol{S}}:\boldsymbol{C} \right)
            \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}
        \right)

    ..  math::

        \bar{\mathbb{C}} = I_3^{-2/3} \hat{\mathbb{C}}

    The contractions with the projection tensors are not evaluated explicitly. Instead,
    the projection is simplified to double-dot products with the right Cauchy-Green
    deformation tensor and dyadic products. The major symmetry of the elasticity tensor
    is not required.

    ..  math::

        \mathbb{P} : \bar{\mathbb{C}} : \mathbb{P}^T = \bar{\mathbb{C}}
            - \frac{1}{3} \left(
                \left( \bar{\mathbb{C}} : \boldsymbol{C} \right)
                \otimes \boldsymbol{C}^{-1}
                + \boldsymbol{C}^{-1} \otimes
                \left( \boldsymbol{C} : \bar{\mathbb{C}} \right)
            \right)
            + \frac{1}{9} \left(
                \boldsymbol{C} : \bar{\mathbb{C}} : \boldsymbol{C}
            \right) \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}

    For the variation and linearization of the virtual work of internal forces, the
    output quantities have to be transformed: The second Piola-Kirchhoff stress tensor
    is converted into the  deformation gradient work-conjugate first Piola-Kirchhoff
    stress tensor, along with its fourth-order elasticity tensor. Also, the so-called
    geometric tangent stiffness component (initial stress matrix) is added to the
    fourth-order elasticity tensor.

    ..  math::

        \delta W_{int} &=
            - \int_V \boldsymbol{P} : \delta \boldsymbol{F} ~ dV

        \Delta \delta W_{int} &=
            - \int_V \delta \boldsymbol{F} : \mathbb{A} : \Delta \boldsymbol{F} ~ dV

    where

    ..  math::

        \boldsymbol{P} &= \boldsymbol{F} \boldsymbol{S}

        \mathbb{A}_{iJkL} &= F_{iI} F_{kK} \mathbb{C}_{IJKL} + \delta_{ik} S_{JL}

    """

    def __init__(self, material, parallel=False, finalize=True, force=None, area=0):
        self.material = material

        # initial variables for calling
        # ``self.gradient(self.x)`` and ``self.hessian(self.x)``
        self.x = [material.x[0], material.x[-1]]

        super().__init__(parallel=parallel, finalize=finalize, force=force, area=area)

    def kinematics(self, x):
        """The kinematics of the distortional space.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        :class:`DistortionalKinematics <.spaces.DistortionalKinematics>`
            The deformation gradient, the right Cauchy-Green deformation tensor, its
            third invariant, its inverse and its distortional part.
        """

        F = x[0]
        C = self._right_cauchy_green(F)
        I3 = det(C)

        return DistortionalKinematics(
            F=F, C=C, I3=I3, invC=inv(C, determinant=I3), Cu=I3 ** (-1 / 3) * C
        )

    def _gradient(self, x):
        k = self.kinematics(x)
        dWudCu, statevars_new, _ = _material_derivatives(self.material, k.Cu, x[-1])
        S = distortional_stress(k, dWudCu)

        return [self.piola(F=k.F, S=S), statevars_new]

    def _hessian(self, x):
        k = self.kinematics(x)
        dWudCu, statevars_new, d2WudCudCu = _material_derivatives(
            self.material, k.Cu, x[-1], hessian=True
        )
        S = distortional_stress(k, dWudCu)
        C4 = distortional_elasticity(k, dWudCu, d2WudCudCu)

        return [self.piola(F=k.F, S=S, C4=C4, invC=k.invC)]


def _scaled_stress(k, dWudCu):
    """The scaled stress tensor of the distortional space and its double-dot product with
    the right Cauchy-Green deformation tensor."""

    Sb = 2 * k.I3 ** (-1 / 3) * dWudCu
    return Sb, ddot(Sb, k.C)


def distortional_stress(k, dWudCu, JdU=0):
    """The projected second Piola-Kirchhoff stress tensor of the distortional space.

    Optionally, the stress tensor ``JdU * invC`` of a dilatational part is added, with
    the first derivative of ``U(J)``, multiplied by ``J``.
    """

    Sb, SbC = _scaled_stress(k, dWudCu)
    return Sb - (SbC / 3 - JdU) * k.invC


def distortional_elasticity(k, dWudCu, d2WudCudCu, JdU=0, J2d2U=0):
    """The projected elasticity tensor of the distortional space.

    Optionally, the elasticity tensor ``(JdU + J2d2U) * dya(invC, invC) - 2 * JdU *
    cdya(invC, invC)`` of a dilatational part is added, with the first and second
    derivatives of ``U(J)``, multiplied by ``J`` and ``J**2``. This only changes the
    factors of the tensor products of the distortional part.
    """

    Sb, SbC = _scaled_stress(k, dWudCu)

    C4 = (2 / 3 * SbC - 2 * JdU) * cdya(k.invC, k.invC)

    # The dyadic products are collected as A (x) invC + invC (x) B. The terms with
    # invC (x) invC are included in A.
    A = (2 / 9 * SbC + JdU + J2d2U) * k.invC - 2 / 3 * Sb
    B = -2 / 3 * Sb

    if np.any(d2WudCudCu):
        C4b = 4 * k.I3 ** (-2 / 3) * d2WudCudCu
        C4bC = ddot(C4b, k.C, mode=(4, 2))
        CC4b = ddot(k.C, C4b, mode=(2, 4))
        CC4bC = ddot(k.C, C4bC)

        C4 += C4b
        A = A + CC4bC / 9 * k.invC - C4bC / 3
        B = B - CC4b / 3

    C4 += dya(A, k.invC)
    C4 += dya(k.invC, B)

    return C4


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DistortionalKinematics:
    """The kinematics of the distortional space.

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
    Cu : ndarray
        The distortional (unimodular) part of the right Cauchy-Green deformation tensor.
    """

    F: np.ndarray
    C: np.ndarray
    I3: np.ndarray
    invC: np.ndarray
    Cu: np.ndarray
