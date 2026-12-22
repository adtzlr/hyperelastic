import numpy as np

from .._derivatives import InvariantsGradient, InvariantsHessian
from .._parameters import Parameter


class NeoHookeCompressible:
    r"""Compressible Neo-Hookean isotropic hyperelastic material formulation based on the
    first and third invariant of the right Cauchy-Green deformation tensor
    [SimoPister1984]_. The strain energy density per unit undeformed volume is given
    with the volume ratio :math:`J = \sqrt{I_3}`.

    ..  math::

        \psi(I_1, I_3) = \frac{\mu}{2} \left( I_1 - 3 \right) - \mu \ln J
            + \frac{\lambda}{2} \ln^2 J

    The non-zero partial derivatives of the strain energy density w.r.t. the invariants
    are given below.

    ..  math::

        \frac{\partial \psi}{\partial I_1} &= \frac{\mu}{2}

        \frac{\partial \psi}{\partial I_3} &=
            \frac{1}{2 I_3} \left( \lambda \ln J - \mu \right)

        \frac{\partial^2 \psi}{\partial I_3~\partial I_3} &=
            \frac{1}{4 I_3^2} \left( \lambda - 2 \left( \lambda \ln J - \mu \right)
            \right)

    Parameters
    ----------
    mu : float or ndarray
        The shear modulus :math:`\mu` (second Lamé constant).
    lmbda : float or ndarray
        The first Lamé constant :math:`\lambda`.

    Notes
    -----
    This is a coupled formulation for the :class:`deformation space
    <.spaces.Deformation>`. The undeformed state is stress-free and the material
    parameters are the Lamé constants of the linear-elastic material. The initial bulk
    modulus is :math:`K = \lambda + \frac{2}{3} \mu`.

    In the :class:`distortional space <.spaces.Distortional>`, the terms with the volume
    ratio have no effect.

    ..  note::
        The undeformed state is only stress-free for the
        :class:`invariants framework <.frameworks.Invariants>`. For the
        :class:`generalized-invariants framework <.frameworks.GeneralizedInvariants>`
        with the :func:`deformation <.models.generalized.deformation>`, this requires an
        exponent of two.

    The framework is evaluated by the right Cauchy-Green deformation tensor. Hence,
    inverted deformations with a negative determinant of the deformation gradient are not
    detected.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.NeoHookeCompressible(mu=1.0, lmbda=2.0)
    >>> umat = hel.DeformationSpace(hel.InvariantsFramework(model))
    >>> umat.kwargs
    {'mu': 1.0, 'lmbda': 2.0}
    """

    mu = Parameter()
    lmbda = Parameter()

    def __init__(self, mu, lmbda):
        self.mu = mu
        self.lmbda = lmbda

    def gradient(self, I1, I2, I3, statevars):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the invariants of the right Cauchy-Green deformation tensor."""

        lnJ = np.log(I3) / 2

        return InvariantsGradient(
            dWdI1=self.mu / 2 * np.ones_like(I1),
            dWdI3=(self.lmbda * lnJ - self.mu) / (2 * I3),
        )

    def hessian(self, I1, I2, I3, statevars):
        """The hessian as the second partial derivatives of the strain energy function
        w.r.t. the invariants of the right Cauchy-Green deformation tensor."""

        lnJ = np.log(I3) / 2

        return InvariantsHessian(
            d2WdI3dI3=(self.lmbda - 2 * (self.lmbda * lnJ - self.mu)) / (4 * I3**2)
        )
