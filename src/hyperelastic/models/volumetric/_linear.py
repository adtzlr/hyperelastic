import numpy as np

from .._parameters import Parameter


class Linear:
    r"""The volumetric part of the strain energy function with a linear first derivative
    w.r.t. the volume ratio :math:`J = \det(\boldsymbol{F})`.

    ..  math::

        U(J) &= \frac{K}{2} \left( J - 1 \right)^2

        U'(J) &= K \left( J - 1 \right)

        U''(J) &= K

    Parameters
    ----------
    bulk : float
        The bulk modulus :math:`K`. This is a material parameter in ``kwargs``.

    Notes
    -----
    This is the most simple volumetric model for nearly-incompressible materials. The
    function is convex, but the energy of a vanishing volume :math:`J \rightarrow 0` is
    finite. The function is also defined for inverted deformations
    :math:`J \le 0`, but the results of all spaces are ``nan`` in this case.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    >>> framework = hel.InvariantsFramework(model)
    >>> U = hel.models.volumetric.Linear(bulk=5000.0)

    >>> umat = hel.DistortionalSpace(framework) & hel.DilatationalSpace(U)
    >>> umat.kwargs["bulk"]
    5000.0
    """

    bulk = Parameter()

    def __init__(self, bulk):
        self.bulk = bulk

    def __call__(self, J):
        "The volumetric part of the strain energy function."
        return self.bulk / 2 * (J - 1) ** 2

    def dUdJ(self, J):
        "The first derivative w.r.t. the volume ratio."
        return self.bulk * (J - 1)

    def d2UdJdJ(self, J):
        "The second derivative w.r.t. the volume ratio."
        return self.bulk * np.ones_like(J)
