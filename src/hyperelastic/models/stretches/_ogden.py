import numpy as np

from .._derivatives import StretchesGradient, StretchesHessian
from .._parameters import Parameter


class Ogden:
    r"""Ogden isotropic hyperelastic material formulation based on the principal
    stretches [Ogden1972]_. The strain energy density per unit undeformed volume is given as a sum of
    individual contributions from the principal stretches.

    Parameters
    ----------
    mu : float or array_like
        Shear moduli for each term in the Ogden model.
    alpha : float or array_like
        Stretch exponents for each term in the Ogden model.

    Notes
    -----
    The principal stretches are identified by the index :math:`\alpha`. Hence, the
    material parameters of a term :math:`p` are denoted by :math:`\mu_p` and :math:`k_p`
    (the parameter ``alpha``) in the mathematical formulation.

    ..  math::

        \psi &= \sum_\alpha \sum_p \psi_p(\lambda_\alpha)

        \psi_p(\lambda_\alpha) &= \frac{2 \mu_p}{k_p^2} \left(
            \lambda_\alpha^{k_p} - 1 \right)

    The sum of the shear moduli of all terms is equal to the initial shear modulus.

    ..  math::

        \mu = \sum_p \mu_p

    The first partial derivatives of the strain energy density w.r.t. the
    principal stretches are required for the principal values of the stress.

    ..  math::

        \frac{\partial \psi}{\partial \lambda_\alpha} =
            \sum_p \frac{2 \mu_p}{k_p} \lambda_\alpha^{k_p - 1}

    Furthermore, the second partial derivatives of the strain energy density w.r.t. the
    principal stretches, necessary for the principal components of the elastic tangent
    moduli, are carried out. The mixed second partial derivatives are zero.

    ..  math::

        \frac{\partial^2 \psi}{\partial \lambda_\alpha~\partial \lambda_\alpha} =
            \sum_p \frac{2 \mu_p (k_p - 1)}{k_p} \lambda_\alpha^{k_p - 2}

    """

    mu = Parameter()
    alpha = Parameter()

    def __init__(self, mu, alpha):
        # the material parameters
        self.kwargs = dict(mu=mu, alpha=alpha)

    def _terms(self, dtype):
        """Return an iterator for the material parameters of the terms. Scalars are
        treated as one term, e.g. FElupe passes lists with one item as scalars."""

        return zip(
            np.atleast_1d(np.asarray(self.mu, dtype=dtype)),
            np.atleast_1d(np.asarray(self.alpha, dtype=dtype)),
        )

    def gradient(self, stretches, statevars):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the principal stretches."""

        dWdλα = np.zeros_like(stretches)

        for mu, alpha in self._terms(stretches.dtype):
            dWdλα += 2 * mu / alpha * stretches ** (alpha - 1)

        return StretchesGradient(dWdλ=dWdλα, statevars=statevars)

    def hessian(self, stretches, statevars):
        """The hessian as the second partial derivatives of the strain energy function
        w.r.t. the principal stretches."""

        d2Wdλαdλα = np.zeros_like(stretches)

        for mu, alpha in self._terms(stretches.dtype):
            d2Wdλαdλα += 2 * mu / alpha * (alpha - 1) * stretches ** (alpha - 2)

        return StretchesHessian(
            d2Wdλ1dλ1=d2Wdλαdλα[0], d2Wdλ2dλ2=d2Wdλαdλα[1], d2Wdλ3dλ3=d2Wdλαdλα[2]
        )
