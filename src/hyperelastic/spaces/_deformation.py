from dataclasses import dataclass

import numpy as np

from ._space import Space, _material_derivatives


class Deformation(Space):
    r"""The deformation space.

    This class takes a Total-Lagrange material formulation and applies it on the
    deformation space.

    ..  math::

        \psi = \psi(\boldsymbol{C}(\boldsymbol{F}))

    The gradient of the strain energy function is carried out w.r.t. the Green Lagrange
    strain tensor. Hence, the work-conjugate stress tensor here refers to the second
    Piola-Kirchhoff stress tensor.

    ..  math::

        \boldsymbol{S} = \frac{\partial \psi}{\partial \frac{1}{2}\boldsymbol{C}}

    The hessian of the strain energy function is carried out w.r.t. the Green-Lagrange
    strain tensor. Hence, the work-conjugate elasticity tensor here refers to the
    fourth-order Total-Lagrangian elasticity tensor.

    ..  math::

        \mathbb{C} = \frac{\partial^2 \psi}{\partial \frac{1}{2}\boldsymbol{C}~
            \partial \frac{1}{2}\boldsymbol{C}}


    Given a Total-Lagrange material formulation, for the variation and linearization of
    the virtual work of internal forces, the output quantities have to be transformed:
    The second Piola-Kirchhoff stress tensor is converted into the deformation gradient
    work-conjugate first Piola-Kirchhoff stress tensor, along with its fourth-order
    elasticity tensor. Also, the so-called geometric tangent stiffness component
    (initial stress matrix) is added to the fourth-order elasticity tensor.

    ..  math::

        \delta W_{int} &=
            - \int_V \boldsymbol{P} : \delta \boldsymbol{F} ~ dV

        \Delta \delta W_{int} &=
            - \int_V \delta \boldsymbol{F} : \mathbb{A} : \Delta \boldsymbol{F} ~ dV

    where

    ..  math::

        \boldsymbol{P} &= \boldsymbol{F} \boldsymbol{S}

        \mathbb{A}_{iJkL} &= F_{iI} F_{kK} \mathbb{C}_{IJKL} + \delta_{ik} S_{JL}

    ..  note::
        A strain energy function which is formulated for incompressible materials, e.g.
        the Neo-Hookean model :math:`\psi = C_{10} (I_1 - 3)`, is not stress-free at the
        undeformed state if it is applied on the deformation space,

        ..  math::

            \boldsymbol{P}(\boldsymbol{F} = \boldsymbol{1}) = 2 C_{10} \boldsymbol{1}

        A hydrostatic pressure, which results from the constraint of incompressibility,
        or an additional volumetric term, e.g. :math:`-2 C_{10} \ln J`, is required.

    """

    def __init__(self, material, parallel=False, finalize=True, force=None, area=0):
        self.material = material

        # initial variables for calling
        # ``self.gradient(self.x)`` and ``self.hessian(self.x)``
        self.x = [material.x[0], material.x[-1]]

        super().__init__(parallel=parallel, finalize=finalize, force=force, area=area)

    def kinematics(self, x):
        """The kinematics of the deformation space.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        :class:`DeformationKinematics <.spaces.DeformationKinematics>`
            The deformation gradient and the right Cauchy-Green deformation tensor.
        """

        F = x[0]
        return DeformationKinematics(F=F, C=self._right_cauchy_green(F))

    def _gradient(self, x):
        k = self.kinematics(x)
        dWdC, statevars_new, _ = _material_derivatives(self.material, k.C, x[-1])

        S = 2 * dWdC

        return [self.piola(F=k.F, S=S), statevars_new]

    def _hessian(self, x):
        k = self.kinematics(x)
        dWdC, statevars_new, d2WdCdC = _material_derivatives(
            self.material, k.C, x[-1], hessian=True
        )

        S = 2 * dWdC

        return [self.piola(F=k.F, S=S, C4=4 * d2WdCdC)]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DeformationKinematics:
    """The kinematics of the deformation space.

    Attributes
    ----------
    F : ndarray
        The deformation gradient.
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    """

    F: np.ndarray
    C: np.ndarray
