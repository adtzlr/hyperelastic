import numpy as np

from .._parameters import Parameter


class SethHill:
    r"""The volumetric part of the strain energy function as a quadratic function of a
    generalized (Seth-Hill) strain [Hill1968]_ of the volume ratio
    :math:`J = \det(\boldsymbol{F})`.

    ..  math::

        E &= \frac{1}{k} \left( J^k - 1 \right)

        U(J) &= \frac{K}{2} E^2

        U'(J) &= K E J^{k-1}

        U''(J) &= K \left( J^{2k-2} + (k - 1) E J^{k-2} \right)

    The limit :math:`E = \ln J` is used for :math:`k = 0`. For :math:`k = 1`, this is the
    :class:`linear model <.models.volumetric.Linear>`.

    Parameters
    ----------
    bulk : float
        The bulk modulus :math:`K`. This is a material parameter in ``kwargs``.
    exponent : float
        The exponent :math:`k` of the strain. It is constant, i.e. not a material
        parameter in ``kwargs``.

    Notes
    -----
    The second derivative at the undeformed state is the bulk modulus,
    :math:`U''(1) = K`, for all exponents.

    The function is convex for :math:`1/2 \le k \le 1`. For lower exponents, it is not
    convex for large volume ratios, e.g. :math:`J > e` for :math:`k = 0`. For higher
    exponents, it is not convex for small volume ratios. The energy of a vanishing volume
    :math:`J \rightarrow 0` is only unbounded for :math:`k \le 0`.

    The derivatives are ``nan`` for inverted deformations :math:`J \le 0`.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    >>> framework = hel.InvariantsFramework(model)
    >>> U = hel.models.volumetric.SethHill(bulk=50.0, exponent=0.5)

    >>> umat = hel.DistortionalSpace(framework) & hel.DilatationalSpace(U)
    >>> umat.kwargs["bulk"]
    50.0
    """

    bulk = Parameter()

    def __init__(self, bulk, exponent):
        self.bulk = bulk
        self.exponent = exponent

    def _strain(self, J):
        "Return the volume ratio (nan if it is not valid) and the strain."
        k = self.exponent
        J = np.where(J > 0, J, np.nan)

        if k == 0:
            return J, np.log(J)

        # no loss of significance for small exponents
        return J, np.expm1(k * np.log(J)) / k

    def __call__(self, J):
        "The volumetric part of the strain energy function."
        J, E = self._strain(J)
        return self.bulk * E**2 / 2

    def dUdJ(self, J):
        "The first derivative w.r.t. the volume ratio."
        J, E = self._strain(J)
        return self.bulk * E * J ** (self.exponent - 1)

    def d2UdJdJ(self, J):
        "The second derivative w.r.t. the volume ratio."
        k = self.exponent
        J, E = self._strain(J)
        return self.bulk * (J ** (2 * k - 2) + (k - 1) * E * J ** (k - 2))
