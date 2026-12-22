import numpy as np

from .._parameters import Parameter


class SimoTaylor:
    r"""The volumetric part of the strain energy function by Simo and Taylor
    [SimoTaylor1991]_ as a function of the volume ratio
    :math:`J = \det(\boldsymbol{F})`.

    ..  math::

        U(J) &= \frac{K}{4} \left( J^2 - 1 - 2 \ln J \right)

        U'(J) &= \frac{K}{2} \left( J - \frac{1}{J} \right)

        U''(J) &= \frac{K}{2} \left( 1 + \frac{1}{J^2} \right)

    Parameters
    ----------
    bulk : float
        The bulk modulus :math:`K`. This is a material parameter in ``kwargs``.

    Notes
    -----
    The function is convex and unbounded for :math:`J \rightarrow 0` and
    :math:`J \rightarrow \infty`, see [HartmannNeff2003]_ for a comparison of volumetric
    functions. The second derivative at the undeformed state is the bulk modulus,
    :math:`U''(1) = K`.

    The derivatives are ``nan`` for inverted deformations :math:`J \le 0`.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    >>> framework = hel.InvariantsFramework(model)
    >>> U = hel.models.volumetric.SimoTaylor(bulk=50.0)

    >>> umat = hel.DistortionalSpace(framework) & hel.DilatationalSpace(U)
    >>> umat.kwargs["bulk"]
    50.0
    """

    bulk = Parameter()

    def __init__(self, bulk):
        self.bulk = bulk

    def __call__(self, J):
        "The volumetric part of the strain energy function."
        J = np.where(J > 0, J, np.nan)
        return self.bulk / 4 * (J**2 - 1 - 2 * np.log(J))

    def dUdJ(self, J):
        "The first derivative w.r.t. the volume ratio."
        J = np.where(J > 0, J, np.nan)
        return self.bulk / 2 * (J - 1 / J)

    def d2UdJdJ(self, J):
        "The second derivative w.r.t. the volume ratio."
        J = np.where(J > 0, J, np.nan)
        return self.bulk / 2 * (1 + 1 / J**2)
