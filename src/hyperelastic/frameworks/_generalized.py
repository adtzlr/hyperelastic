from dataclasses import dataclass

import numpy as np

from ..models._derivatives import _invariants_gradient, _invariants_hessian
from ._stretches import Stretches, StretchesKinematics


class GeneralizedInvariants(Stretches):
    r"""Generalized-invariants isotropic hyperelastic material formulation based on the
    principal stretches.

    ..  math::

        \psi = \psi \left(
            I_1\left( E_1, E_2, E_3 \right),
            I_2\left( E_1, E_2, E_3 \right),
            I_3\left( E_1, E_2, E_3 \right) \right)

    The three principal invariants

    ..  math::

        J_1 &= E_1 + E_2 + E_3

        J_2 &= E_1 E_2 + E_2 E_3 + E_1 E_3

        J_3 &= E_1 E_2 E_3

    are formulated on a one-dimensional strain-stretch relation. For the family of
    Seth-Hill strain measures see [Hill1968]_ and [MieheLambrecht2001]_. One-parameter
    families of invariants based on powers of the principal stretches, without a
    normalization, are also given by [AnssariBenamGorielySaccomandi2024]_ and
    [PuglisiFazioSaccomandi2026]_.

    ..  math::

        E_\alpha &= f(\lambda_\alpha)

        E'_\alpha &= f'(\lambda_\alpha) = \frac{\partial f(\lambda_\alpha)}
            {\partial \lambda_\alpha}

        E''_\alpha &= f''(\lambda_\alpha) = \frac{\partial^2 f(\lambda_\alpha)}
            {\partial \lambda_\alpha~\partial \lambda_\alpha}

    Depending on the strain-stretch relation, the invariants contain deformation-
    independent values.

    ..  math::

        J_{1,0} &= J_1(E_\alpha(\lambda_\alpha=1))

        J_{2,0} &= J_2(E_\alpha(\lambda_\alpha=1))

        J_{3,0} &= J_3(E_\alpha(\lambda_\alpha=1))

    The deformation-dependent parts of the invariants are scaled by deformation-
    independent coefficients of normalization. The deformation-independent parts are
    re-added after the scaling.

    ..  math::

        I_1 &= c_1 (J_1 - J_{1,0}) + J_{1,0}

        I_2 &= c_2 (J_2 - J_{2,0}) + J_{2,0}

        I_3 &= J_3

    Note that the scaling is only applied to the first and second invariant, as the
    third invariant does not contribute to the strain energy function at the undeformed
    state.

    ..  math::

        E_0 &= E(\lambda=1)

        E'_0 &= E'(\lambda=1)

        E''_0 &= E''(\lambda=1)

    The coefficients of normalization are chosen such that the initial shear modulus
    does not depend on the strain-stretch relation. For this purpose, the second
    derivatives of the invariants w.r.t. the stretch are evaluated at the undeformed
    state of an incompressible uniaxial deformation

    ..  math::

        \lambda_1 = \lambda \qquad \lambda_2 = \lambda_3 = \lambda^{-1/2}

    where the first derivatives are zero. The strain and its derivatives must also be
    provided for a reference strain, e.g. the Green-Lagrange strain measure (at the
    undeformed state).

    ..  math::

        J''_{1,0} &= \frac{3}{2} \left( E''_0 + E'_0 \right)

        J''_{2,0} &= \frac{3}{2} \left( (2 E_0 (E''_0 + E'_0)) - E'^2_0 \right)

    ..  math::

        c_1 &= \frac{J''_{1,0,ref}}{J''_{1,0}}

        c_2 &= \frac{J''_{2,0,ref}}{J''_{2,0}}

    The normalization of the invariants was introduced in version 0.6.0 of this package
    and has its present form since version 0.9.0 (both August 2023).

    With the reference exponent of two, this leads to :math:`c_1 = 2/k` and
    :math:`c_2 = 1` for the :func:`strain <.models.generalized.strain>` and
    :math:`c_1 = c_2 = 4/k^2` for the
    :func:`deformation <.models.generalized.deformation>`, both with the exponent
    :math:`k`.

    For the limit :math:`k \rightarrow 0`, i.e. the logarithmic (Hencky) strain, the
    second derivative :math:`J''_{1,0}` is zero and the coefficient :math:`c_1` is
    unbounded, for the deformation also :math:`c_2`. The normalized invariants have
    finite limits for isochoric deformations with
    :math:`\lambda_1 \lambda_2 \lambda_3 = 1`. Both limits depend on the same quantity.

    ..  math::

        \lim_{k \rightarrow 0} I_1 &= J_{1,0} + \frac{J''_{1,0,ref}}{3} \left(
            \ln^2 \lambda_1 + \ln^2 \lambda_2 + \ln^2 \lambda_3 \right)

        \lim_{k \rightarrow 0} I_2 &= J_{2,0} + \frac{J''_{2,0,ref}}{3} \left(
            \ln^2 \lambda_1 + \ln^2 \lambda_2 + \ln^2 \lambda_3 \right)

    With the reference exponent of two, the factors are :math:`1` and :math:`-1/2` for
    the :func:`strain <.models.generalized.strain>` and both :math:`2` for the
    :func:`deformation <.models.generalized.deformation>`. These limits are used for an
    exponent of zero. Without the normalization, the first invariant of the strain is
    :math:`J_1 = \ln(\lambda_1 \lambda_2 \lambda_3)`, i.e. it only depends on the change
    of the volume.

    ..  note::

        Both invariants depend on the same quantity in the limit. The parameters which
        are related to the first and the second invariant, e.g. ``C10`` and ``C01`` of
        the Mooney-Rivlin model, can't be identified independently: only one of them
        is necessary for an exponent of zero and their identification is ill-conditioned
        for exponents close to zero.

    ..  note::

        If the deformation is not isochoric, an additional part of the invariants, which
        is proportional to :math:`\ln(\lambda_1 \lambda_2 \lambda_3) / k`, is unbounded.
        It only contributes to the hydrostatic stress and is neglected for an exponent
        of zero. The :class:`distortional space <.spaces.Distortional>` is not affected,
        because it evaluates the framework for isochoric deformations and projects the
        stress. In the :class:`deformation space <.spaces.Deformation>`, the hydrostatic
        stress of an exponent of zero is not the limit of small exponents.

    ..  note::

        Avoid very small non-zero exponents. The relative error of the elasticity tensor
        due to the loss of significance is proportional to :math:`\epsilon / k^2`, with
        the machine precision :math:`\epsilon`, if the model is not linear in the
        invariants. For double precision, it is about 1e-7 for :math:`k` = 1e-4 but
        1e-3 for :math:`k` = 1e-6. Use an exponent of zero instead.

    The first partial derivatives of the strain energy function w.r.t. the invariants

    ..  math::

        \psi_{,1} &= \frac{\partial \psi}{\partial I_1}

        \psi_{,2} &= \frac{\partial \psi}{\partial I_2}

        \psi_{,3} &= \frac{\partial \psi}{\partial I_3}

    and the partial derivatives of the invariants w.r.t. the principal stretches are
    defined. From here on, this is consistent with any invariant-based hyperelastic
    material formulation, except for the factors of normalization.

    ..  math::

        \frac{\partial I_1}{\partial E_\alpha} &= c_1

        \frac{\partial I_2}{\partial E_\alpha} &= c_2 \left( E_\beta + E_\gamma \right)

        \frac{\partial I_3}{\partial E_\alpha} &= E_\beta E_\gamma

    The first partial derivatives of the strain energy density w.r.t. the
    principal stretches are required for the principal values of the stress.

    ..  math::

        \frac{\partial \psi}{\partial \lambda_\alpha} =
            \frac{\partial \psi}{\partial I_1} \frac{\partial I_1}{\partial E_\alpha}
            \frac{\partial E_\alpha}{\partial \lambda_\alpha}
            + \frac{\partial \psi}{\partial I_2} \frac{\partial I_2}{\partial E_\alpha}
            \frac{\partial E_\alpha}{\partial \lambda_\alpha}
            + \frac{\partial \psi}{\partial I_3} \frac{\partial I_3}{\partial E_\alpha}
            \frac{\partial E_\alpha}{\partial \lambda_\alpha}


    Furthermore, the second partial derivatives of the strain energy density w.r.t. the
    principal stretches, necessary for the principal components of the elastic tangent
    moduli, are carried out. This is done in two steps: first, the second partial
    derivatives w.r.t. the principal strain components are carried out, followed by the
    projection to the derivatives w.r.t. the principal stretches.

    ..  math::

        \frac{\partial^2 \psi}{\partial E_\alpha~\partial E_\beta} &=
            \frac{\partial^2 \psi}{\partial I_1~\partial I_1}
            \frac{\partial I_1}{\partial E_\alpha}
            \frac{\partial I_1}{\partial E_\beta}
            +
            \frac{\partial^2 \psi}{\partial I_2~\partial I_2}
            \frac{\partial I_2}{\partial E_\alpha}
            \frac{\partial I_2}{\partial E_\beta}
            +
            \frac{\partial^2 \psi}{\partial I_3~\partial I_3}
            \frac{\partial I_3}{\partial E_\alpha}
            \frac{\partial I_3}{\partial E_\beta}

            &+
            \frac{\partial^2 \psi}{\partial I_1~\partial I_2}
            \left(
                \frac{\partial I_1}{\partial E_\alpha}
                \frac{\partial I_2}{\partial E_\beta}
                +
                \frac{\partial I_2}{\partial E_\alpha}
                \frac{\partial I_1}{\partial E_\beta}
            \right)

            &+
            \frac{\partial^2 \psi}{\partial I_2~\partial I_3}
            \left(
                \frac{\partial I_2}{\partial E_\alpha}
                \frac{\partial I_3}{\partial E_\beta}
                +
                \frac{\partial I_3}{\partial E_\alpha}
                \frac{\partial I_2}{\partial E_\beta}
            \right)

            &+
            \frac{\partial^2 \psi}{\partial I_1~\partial I_3}
            \left(
                \frac{\partial I_1}{\partial E_\alpha}
                \frac{\partial I_3}{\partial E_\beta}
                +
                \frac{\partial I_3}{\partial E_\alpha}
                \frac{\partial I_1}{\partial E_\beta}
            \right)

            &+
            \frac{\partial \psi}{\partial I_1}
            \frac{\partial^2 I_1}{\partial E_\alpha~\partial E_\beta}
            +
            \frac{\partial \psi}{\partial I_2}
            \frac{\partial^2 I_2}{\partial E_\alpha~\partial E_\beta}
            +
            \frac{\partial \psi}{\partial I_3}
            \frac{\partial^2 I_3}{\partial E_\alpha~\partial E_\beta}

    ..  math::

        \frac{\partial^2 \psi}{\partial \lambda_\alpha~\partial \lambda_\beta} =
            \frac{\partial E_\alpha}{\partial \lambda_\alpha}
            \frac{\partial^2 \psi}{\partial E_\alpha~\partial E_\beta}
            \frac{\partial E_\beta} {\partial \lambda_\beta}
            +
            \left(
            \frac{\partial \psi}{\partial I_1} \frac{\partial I_1}{\partial E_\alpha}
            +
            \frac{\partial \psi}{\partial I_2} \frac{\partial I_2}{\partial E_\alpha}
            +
            \frac{\partial \psi}{\partial I_3} \frac{\partial I_3}{\partial E_\alpha}
            \right)
            \frac{\partial^2 E_\alpha}{\partial \lambda_\alpha \partial \lambda_\beta}

    Note that
    :math:`\frac{\partial^2 E_\alpha}{\partial \lambda_\alpha~\partial \lambda_\beta} = E''_\alpha \delta_{\alpha\beta}`,
    as :math:`E_\alpha` depends on :math:`\lambda_\alpha` only.

    Parameters
    ----------
    material : object
        An invariant-based model, e.g. :class:`ThirdOrderDeformation
        <.models.invariants.ThirdOrderDeformation>`.
    fun : callable
        The strain-stretch relation, e.g. :func:`strain <.models.generalized.strain>` or
        :func:`deformation <.models.generalized.deformation>`.
    nstatevars : int, optional
        The number of state variables (default is 0).
    include_kwargs : bool, optional
        Include the keyword-arguments of the strain-stretch relation, e.g. the exponent,
        in the ``kwargs`` of the space. Then, they are considered as material parameters
        and are fitted by ``optimize()`` of FElupe. If False, they are constant (default
        is False).
    **kwargs : dict
        The keyword-arguments of the strain-stretch relation, e.g. the exponent.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    >>> framework = hel.GeneralizedInvariantsFramework(
    ...     model,
    ...     fun=hel.models.generalized.deformation,
    ...     exponent=1.4,
    ...     include_kwargs=True,
    ... )
    >>> umat = hel.DistortionalSpace(framework)
    >>> umat.kwargs["exponent"]
    1.4
    """

    def __init__(self, material, fun, nstatevars=0, include_kwargs=False, **kwargs):
        """Initialize the generalized invariant-based isotropic hyperelastic material
        formulation."""

        super().__init__(material=material, nstatevars=nstatevars)

        self.strain = fun
        self.kwargs = kwargs
        self.include_kwargs = include_kwargs

        # raise errors of invalid keyword-arguments on creation
        self._normalization()

    def _normalization(self):
        """Return the coefficients of normalization and the strain at the undeformed
        state. They are always evaluated for the current keyword-arguments, which may be
        changed, e.g. by an optimization.

        A coefficient is None if it is unbounded, i.e. in the logarithmic limit."""

        return self._coefficients()[:3]

    def _coefficients(self):
        """Return the coefficients of normalization, the strain and its first derivative
        at the undeformed state and the second derivatives of the invariants for the
        reference strain."""

        E, dEdλ, d2Edλdλ, E0, dEdλ0, d2Edλdλ0 = self.strain(1, **self.kwargs)

        c1_upper = 3 / 2 * (d2Edλdλ0 + dEdλ0)
        c1_lower = 3 / 2 * (d2Edλdλ + dEdλ)

        c2_upper = 3 * (d2Edλdλ0 + dEdλ0) * E0 - 3 / 2 * dEdλ0**2
        c2_lower = 3 * (d2Edλdλ + dEdλ) * E - 3 / 2 * dEdλ**2

        c1 = c1_upper / c1_lower if c1_lower != 0 else None
        c2 = c2_upper / c2_lower if c2_lower != 0 else None

        # Only the logarithmic strain E + E' ln(λ), or a constant value (E' = 0), is the
        # limit of a normalized strain-stretch relation.
        if (c1 is None and not self._is_logarithmic(E, dEdλ)) or (
            c2 is None and c1 is not None
        ):
            raise ValueError(
                "The generalized invariants can't be normalized because the first or "
                "the second invariant of the strain-stretch relation doesn't "
                "contribute to the initial shear modulus."
            )

        return c1, c2, E, dEdλ, c1_upper, c2_upper

    def _is_logarithmic(self, E0, dEdλ0):
        "Check if the strain is a linear function of the logarithmic stretch."

        λ = np.array([0.5, 2.0, 3.0])
        E = self.strain(λ, **self.kwargs)[0]

        return np.allclose(E, E0 + dEdλ0 * np.log(λ))

    def kinematics(self, C, statevars):
        """The kinematics of the generalized-invariants framework.

        Parameters
        ----------
        C : ndarray
            The right Cauchy-Green deformation tensor (reduced vector storage).
        statevars : ndarray
            The state variables.

        Returns
        -------
        :class:`GeneralizedInvariantsKinematics <.frameworks.GeneralizedInvariantsKinematics>`
            The kinematics of the stretch-based framework, extended by the principal
            strains with their first and second derivatives w.r.t. the principal
            stretches, the (normalized) generalized invariants and their partial
            derivatives w.r.t. the principal strains.
        """

        return self._stretches_kinematics(super().kinematics(C, statevars))

    def _stretches_kinematics(self, k):
        "Extend the kinematics by the principal strains and their invariants."

        E, dEdλ, d2Edλdλ = self.strain(k.λ, **self.kwargs)[:3]
        c1, c2, Eu, dEudλ, c1_upper, c2_upper = self._coefficients()

        # logarithmic limit
        if c1 is None:
            L = np.log(k.λ)
            S = L[0] ** 2 + L[1] ** 2 + L[2] ** 2

            # The strain is constant, use the logarithmic strain instead.
            if dEudλ == 0:
                T = L[0] + L[1] + L[2]
                a1, a2 = c1_upper / 3, c2_upper / 3

                return GeneralizedInvariantsKinematics(
                    C=k.C,
                    λ=k.λ,
                    N=k.N,
                    M=k.M,
                    E=L,
                    dEdλ=1 / k.λ,
                    d2Edλdλ=-1 / k.λ**2,
                    I1=3 * Eu + a1 * S,
                    I2=3 * Eu**2 + a2 * (S + T**2),
                    I3=Eu**3 * np.ones_like(S),
                    dI1dE=2 * a1 * L,
                    dI2dE=2 * a2 * (L + T),
                    dI3dE=np.zeros_like(L),
                    d2I1dEdE=(2 * a1, 0),
                    d2I2dEdE=(4 * a2, 2 * a2),
                    d2I3dEdE=(0, 0),
                )

        # strain invariants
        J1 = E[0] + E[1] + E[2]
        J2 = E[0] * E[1] + E[1] * E[2] + E[2] * E[0]
        J3 = E[0] * E[1] * E[2]

        Eβ = E[[1, 0, 0]]
        Eγ = E[[2, 2, 1]]

        if c1 is None:
            a1 = c1_upper / 3
            I1 = 3 * Eu + a1 * S
            dI1dE = 2 * a1 / dEudλ * L
            d2I1dEdE = (2 * a1 / dEudλ**2, 0)
        else:
            I1 = c1 * J1 - 3 * Eu * (c1 - 1)
            dI1dE = c1 * np.ones_like(E)
            d2I1dEdE = (0, 0)

        return GeneralizedInvariantsKinematics(
            C=k.C,
            λ=k.λ,
            N=k.N,
            M=k.M,
            E=E,
            dEdλ=dEdλ,
            d2Edλdλ=d2Edλdλ,
            I1=I1,
            I2=c2 * J2 - 3 * Eu**2 * (c2 - 1),
            I3=J3,
            dI1dE=dI1dE,
            dI2dE=c2 * (Eβ + Eγ),
            dI3dE=Eβ * Eγ,
            d2I1dEdE=d2I1dEdE,
            d2I2dEdE=(0, c2),
            d2I3dEdE=(0, E[[2, 0, 1]]),
        )

    def _stretch_derivatives(self, k, statevars, hessian=False):
        """The partial derivatives of the strain energy function w.r.t. the principal
        stretches, evaluated by the chain rule with the generalized invariants.

        Returns
        -------
        tuple
            The gradient, the new state variables and the hessian with the components
            ``11, 22, 33, 12, 23, 13`` (None if ``hessian=False``).
        """

        g, statevars_new = _invariants_gradient(
            self.material.gradient(k.I1, k.I2, k.I3, statevars), statevars
        )
        dWdI1, dWdI2, dWdI3 = g.dWdI1, g.dWdI2, g.dWdI3

        dWdλ = np.zeros_like(k.λ)

        if dWdI1 is not None:
            dWdλ += dWdI1 * k.dI1dE * k.dEdλ

        if dWdI2 is not None:
            dWdλ += dWdI2 * k.dI2dE * k.dEdλ

        if dWdI3 is not None:
            dWdλ += dWdI3 * k.dI3dE * k.dEdλ

        if not hessian:
            return dWdλ, statevars_new, None

        h = _invariants_hessian(
            self.material.hessian(k.I1, k.I2, k.I3, statevars), gradient=g
        )
        d2WdI1dI1, d2WdI2dI2, d2WdI3dI3 = h.d2WdI1dI1, h.d2WdI2dI2, h.d2WdI3dI3
        d2WdI1dI2, d2WdI2dI3, d2WdI1dI3 = h.d2WdI1dI2, h.d2WdI2dI3, h.d2WdI1dI3

        dI1dE, dI2dE, dI3dE = k.dI1dE, k.dI2dE, k.dI3dE

        α = [0, 1, 2, 0, 1, 0]
        β = [0, 1, 2, 1, 2, 2]

        d2WdEαdEβ = np.zeros((6, *dWdλ.shape[1:]), dtype=dWdλ.dtype)

        if d2WdI1dI1 is not None:
            d2WdEαdEβ += d2WdI1dI1 * dI1dE[α] * dI1dE[β]

        if d2WdI2dI2 is not None:
            d2WdEαdEβ += d2WdI2dI2 * dI2dE[α] * dI2dE[β]

        if d2WdI3dI3 is not None:
            d2WdEαdEβ += d2WdI3dI3 * dI3dE[α] * dI3dE[β]

        if d2WdI1dI2 is not None:
            d2WdEαdEβ += d2WdI1dI2 * (dI1dE[α] * dI2dE[β] + dI2dE[α] * dI1dE[β])

        if d2WdI2dI3 is not None:
            d2WdEαdEβ += d2WdI2dI3 * (dI2dE[α] * dI3dE[β] + dI3dE[α] * dI2dE[β])

        if d2WdI1dI3 is not None:
            d2WdEαdEβ += d2WdI1dI3 * (dI1dE[α] * dI3dE[β] + dI3dE[α] * dI1dE[β])

        for dWdI, d2IdEdE in [
            (dWdI1, k.d2I1dEdE),
            (dWdI2, k.d2I2dEdE),
            (dWdI3, k.d2I3dEdE),
        ]:
            # normal (11, 22, 33) and mixed (12, 23, 13) components, zero if scalar
            for components, value in zip([slice(0, 3), slice(3, 6)], d2IdEdE):
                if dWdI is not None and not (np.isscalar(value) and value == 0):
                    d2WdEαdEβ[components] += dWdI * value

        # in-place modification (avoid the creation of a new array)
        d2Wdλdλ = d2WdEαdEβ
        d2Wdλdλ *= k.dEdλ[α] * k.dEdλ[β]

        if dWdI1 is not None:
            d2Wdλdλ[:3] += dWdI1 * dI1dE * k.d2Edλdλ

        if dWdI2 is not None:
            d2Wdλdλ[:3] += dWdI2 * dI2dE * k.d2Edλdλ

        if dWdI3 is not None:
            d2Wdλdλ[:3] += dWdI3 * dI3dE * k.d2Edλdλ

        return dWdλ, statevars_new, d2Wdλdλ


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GeneralizedInvariantsKinematics(StretchesKinematics):
    """The kinematics of the generalized-invariants framework.

    Attributes
    ----------
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    λ : ndarray
        The principal stretches.
    N : ndarray
        The normalized eigenvectors of the right Cauchy-Green deformation tensor. The
        first axis refers to the principal stretches.
    M : ndarray
        The eigenbases (dyadic products of the eigenvectors) of the right Cauchy-Green
        deformation tensor (reduced vector storage).
    E : ndarray
        The principal strains.
    dEdλ, d2Edλdλ : ndarray
        The first and second derivatives of the principal strains w.r.t. the principal
        stretches.
    I1, I2, I3 : ndarray
        The (normalized) generalized invariants.
    dI1dE, dI2dE, dI3dE : ndarray
        The partial derivatives of the generalized invariants w.r.t. the principal
        strains.
    d2I1dEdE, d2I2dEdE, d2I3dEdE : tuple of float or ndarray
        The normal ``(11, 22, 33)`` and mixed ``(12, 23, 13)`` components of the second
        partial derivatives of the generalized invariants w.r.t. the principal strains.
    """

    E: np.ndarray
    dEdλ: np.ndarray
    d2Edλdλ: np.ndarray
    I1: np.ndarray
    I2: np.ndarray
    I3: np.ndarray
    dI1dE: np.ndarray
    dI2dE: np.ndarray
    dI3dE: np.ndarray
    d2I1dEdE: tuple
    d2I2dEdE: tuple
    d2I3dEdE: tuple
