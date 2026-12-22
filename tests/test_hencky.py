"""The logarithmic limit (zero exponent) of the generalized invariants."""

import numpy as np
import pytest

import hyperelastic as hel

PARAMETERS = {
    "C10": dict(C10=0.5),
    "C01": dict(C01=0.2),
    "third-order": dict(C10=0.5, C01=0.2, C11=0.02, C20=0.05, C30=0.01),
}


def framework(fun, exponent, parameters=None, **kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(
        **(PARAMETERS["third-order"] if parameters is None else parameters),
        strain=fun == "strain",
    )
    fun = getattr(hel.models.generalized, fun)
    return hel.GeneralizedInvariantsFramework(
        model, fun=fun, exponent=exponent, **kwargs
    )


def random_deformation(dtype=float, isochoric=False):
    rng = np.random.default_rng(6574)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.3 * rng.uniform(-1, 1, (3, 3, 4, 7))
    if isochoric:
        F = F / np.cbrt(np.linalg.det(F.T).T)
    return F.astype(dtype)


@pytest.mark.parametrize("exponent", [0, 0.0, np.float64(0)])
@pytest.mark.parametrize("fun", ["strain", "deformation"])
def test_invariants(fun, exponent):
    F = random_deformation(isochoric=True)
    C = hel.math.asvoigt(np.einsum("kI...,kJ...->IJ...", F, F))

    k = framework(fun, exponent).kinematics(C, None)
    L = np.log(np.sqrt(np.linalg.eigvalsh(np.einsum("kI...,kJ...->...IJ", F, F))))
    S = np.sum(L**2, axis=-1)

    if fun == "strain":
        assert np.allclose(k.I1, S)
        assert np.allclose(k.I2, -S / 2)
        assert np.allclose(k.I3, np.prod(L, axis=-1))
    else:
        assert np.allclose(k.I1, 3 + 2 * S)
        assert np.allclose(k.I2, 3 + 2 * S)
        assert np.allclose(k.I3, 1)


@pytest.mark.parametrize("parameters", PARAMETERS.values(), ids=PARAMETERS)
@pytest.mark.parametrize("fun", ["strain", "deformation"])
def test_limit(fun, parameters):
    "The stress and the elasticity tensor are the limits of small exponents."

    F = random_deformation()

    def evaluate(exponent):
        umat = hel.DistortionalSpace(framework(fun, exponent, parameters))
        return umat.gradient([F, None])[0], umat.hessian([F, None])[0]

    limit = evaluate(0)
    error = []

    for k in [1e-2, 1e-3]:
        # the mean of positive and negative exponents converges with the order k^2
        mean = [(a + b) / 2 for a, b in zip(evaluate(k), evaluate(-k))]
        error.append([abs(a - b).max() / abs(b).max() for a, b in zip(mean, limit)])

    assert np.all(np.array(error[0]) < 1e-3)
    assert np.allclose(np.divide(*error), 100, rtol=0.05)


@pytest.mark.parametrize("space", [hel.DistortionalSpace, hel.DeformationSpace])
@pytest.mark.parametrize("fun", ["strain", "deformation"])
def test_tangent(fun, space):
    "The elasticity tensor is the derivative of the stress."

    F = random_deformation()
    umat = space(framework(fun, 0))
    A = umat.hessian([F, None])[0]
    h = 1e-5

    for k, L in np.ndindex(3, 3):
        dF = np.zeros((3, 3, 1, 1))
        dF[k, L] = h
        dP = umat.gradient([F + dF, None])[0] - umat.gradient([F - dF, None])[0]
        assert np.allclose(A[:, :, k, L], dP / (2 * h), atol=1e-7)


def test_hencky_model():
    "The Kirchhoff stress of the Hencky model with a logarithmic strain."

    μ = 1.3
    F = random_deformation()
    J = np.linalg.det(F.T).T
    λ2, n = np.linalg.eigh(np.einsum("iK...,jK...->...ij", F, F))
    L = np.log(λ2) / 2
    L = L - L.mean(axis=-1, keepdims=True)
    τ = np.einsum("...a,...ia,...ja->ij...", 2 * μ * L, n, n)

    # W = μ (ln(λ1)² + ln(λ2)² + ln(λ3)²)
    for fun, parameters in [("strain", dict(C10=μ)), ("deformation", dict(C10=μ / 2))]:
        umat = hel.DistortionalSpace(framework(fun, 0, parameters))
        P = umat.gradient([F, None])[0]
        assert np.allclose(np.einsum("iK...,jK...->ij...", P, F), τ)

    # generalized deformation: a second-invariant model is identical
    umat = hel.DistortionalSpace(framework("deformation", 0, dict(C01=μ / 2)))
    P = umat.gradient([F, None])[0]
    assert np.allclose(np.einsum("iK...,jK...->ij...", P, F), τ)
    assert np.all(J > 0)


@pytest.mark.parametrize("fun", ["strain", "deformation"])
def test_dtype(fun):
    F = random_deformation()
    umat = hel.DistortionalSpace(framework(fun, 0))

    for method in [umat.gradient, umat.hessian]:
        single = method([F.astype(np.float32), None])[0]
        double = method([F, None])[0]
        assert single.dtype == np.float32
        assert np.allclose(single, double, atol=1e-4 * abs(double).max())


def test_include_kwargs():
    "The exponent may be changed to zero, e.g. by an optimization."

    F = random_deformation()
    umat = hel.DistortionalSpace(framework("strain", 1.0, include_kwargs=True))
    umat.kwargs["exponent"] = 0.0
    P = hel.DistortionalSpace(framework("strain", 0)).gradient([F, None])[0]
    assert np.allclose(umat.gradient([F, None])[0], P)


def test_user_defined():
    F = random_deformation()
    ref = hel.models.generalized.strain(1, 2)[3:]
    model = hel.models.invariants.ThirdOrderDeformation(
        **PARAMETERS["third-order"], strain=True
    )

    def logarithmic(λ):
        return np.log(λ), 1 / λ, -1 / λ**2, *ref

    umat = hel.DistortionalSpace(
        hel.GeneralizedInvariantsFramework(model, fun=logarithmic)
    )
    P = hel.DistortionalSpace(framework("strain", 0)).gradient([F, None])[0]
    assert np.allclose(umat.gradient([F, None])[0], P)

    # not normalizable: no contribution to the initial shear modulus
    def cubic(λ):
        L = np.log(λ)
        return L + L**3, (1 + 3 * L**2) / λ, (6 * L - 1 - 3 * L**2) / λ**2, *ref

    with pytest.raises(ValueError, match="normalized"):
        hel.GeneralizedInvariantsFramework(model, fun=cubic)

    # the second invariant is not normalizable
    def shifted(λ):
        return λ - 0.5, 1 + 0 * λ, 0 * λ, *ref

    with pytest.raises(ValueError, match="normalized"):
        hel.GeneralizedInvariantsFramework(model, fun=shifted)
