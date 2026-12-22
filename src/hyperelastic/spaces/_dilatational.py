from dataclasses import dataclass

import numpy as np

from ..math import cdya, ddot, det, dya, eye, inv, trace
from ._space import Space


class Dilatational(Space):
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
