import numpy as np

from .._derivatives import InvariantsGradient, InvariantsHessian
from .._parameters import Parameter


class ThirdOrderDeformation:
    r"""Third Order Deformation isotropic hyperelastic material formulation based on the
    first and second invariant of the right Cauchy-Green deformation tensor
    [JamesGreenSimpson1975]_. The strain energy density per unit undeformed volume is
    given as a sum of multivariate polynomials.

    ..  math::

        \psi(I_1, I_2) =
            \sum_{(i+j) \ge 1}^{(i+2j) \le 3} C_{ij}~(I_1 - 3)^i (I_2 - 3)^j

    The first partial derivatives of the strain energy density w.r.t. the
    invariants are given below.

    ..  math::

        \frac{\partial \psi}{\partial I_1} &=
            \sum_{i \ge 1} C_{ij}~i~(I_1 - 3)^{i-1} (I_2 - 3)^j

        \frac{\partial \psi}{\partial I_2} &=
            \sum_{j \ge 1} C_{ij}~(I_1 - 3)^i~j~(I_2 - 3)^{j-1}

    Furthermore, the second partial derivatives of the strain energy density w.r.t. the
    invariants are carried out.

    ..  math::

        \frac{\partial^2 \psi}{\partial I_1~\partial I_1} &=
            \sum_{i \ge 2} C_{ij}~i~(i-1)~(I_1 - 3)^{i-2} (I_2 - 3)^j

        \frac{\partial^2 \psi}{\partial I_2~\partial I_2} &=
            \sum_{j \ge 2} C_{ij}~(I_1 - 3)^i~j~(j-1)~(I_2 - 3)^{j-2}

        \frac{\partial^2 \psi}{\partial I_1~\partial I_2} &=
            \sum_{i \ge 1, j \ge 1} C_{ij}~i~(I_1 - 3)^{i-1}~j~(I_2 - 3)^{j-1}

    Parameters
    ----------
    C10, C01, C11, C20, C30 : float or ndarray, optional
        The material parameters (default is 0). Each material parameter is a scalar or an
        array which is broadcastable to the invariants, e.g. with one value per cell. They
        are stored in ``kwargs``.
    strain : bool, optional
        The invariants are strain-based, i.e. they are zero at the undeformed state and
        :math:`I_1` and :math:`I_2` are used instead of :math:`I_1 - 3` and
        :math:`I_2 - 3` (default is False). This is required for the
        :class:`generalized-invariants framework <.frameworks.GeneralizedInvariants>`
        with the :func:`strain <.models.generalized.strain>`.

    Notes
    -----
    The initial shear modulus is

    ..  math::

        \mu = 2 \left( C_{10} + C_{01} \right)

    for deformation-based invariants. The meaning of the material parameters is different
    for strain-based invariants (``strain=True``), where a positive parameter
    :math:`C_{01}` decreases the initial shear modulus.

    ..  math::

        \mu = C_{10} - \frac{1}{2} C_{01}

    """

    C10 = Parameter()
    C01 = Parameter()
    C11 = Parameter()
    C20 = Parameter()
    C30 = Parameter()

    def __init__(self, C10=0, C01=0, C11=0, C20=0, C30=0, strain=False):
        """Initialize the Third Order Deformation material formulation with its
        parameters.
        """

        # the material parameters
        self.kwargs = dict(C10=C10, C01=C01, C11=C11, C20=C20, C30=C30)

        # value of invariants at the undeformed state
        self.undeformed = 0 if strain else 3

    def gradient(self, I1, I2, I3, statevars):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the invariants."""

        C10, C01, C11, C20, C30 = self.C10, self.C01, self.C11, self.C20, self.C30

        dWdI1 = None
        dWdI2 = None

        if np.any(C10) or np.any(C11) or np.any(C20) or np.any(C30):
            dWdI1 = C10

        if np.any(C01) or np.any(C11):
            dWdI2 = C01

        if np.any(C11):
            dWdI1 = dWdI1 + C11 * (I2 - self.undeformed)
            dWdI2 = dWdI2 + C11 * (I1 - self.undeformed)

        if np.any(C20):
            dWdI1 = dWdI1 + C20 * 2 * (I1 - self.undeformed)

        if np.any(C30):
            dWdI1 = dWdI1 + C30 * 3 * (I1 - self.undeformed) ** 2

        return InvariantsGradient(dWdI1=dWdI1, dWdI2=dWdI2, statevars=statevars)

    def hessian(self, I1, I2, I3, statevars):
        """The hessian as the second partial derivatives of the strain energy function
        w.r.t. the invariants."""

        C11, C20, C30 = self.C11, self.C20, self.C30

        d2WdI1dI1 = None
        d2WdI1dI2 = None

        if np.any(C20) or np.any(C30):
            d2WdI1dI1 = C20 * 2 + C30 * 6 * (I1 - self.undeformed)

        if np.any(C11):
            d2WdI1dI2 = C11

        return InvariantsHessian(d2WdI1dI1=d2WdI1dI1, d2WdI1dI2=d2WdI1dI2)
