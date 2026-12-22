"""Tangent of the stretch-based framework in principal axes."""

import felupe as fem
import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.math import astensor, asvoigt, cdya, dya, eigh
from hyperelastic.models import StretchesGradient, StretchesHessian

rotation = fem.math.rotation_matrix(30, axis=0) @ fem.math.rotation_matrix(50, axis=2)
rotation = np.asarray(rotation, dtype=float)


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize(
    "stretches",
    [
        [1.0, 1.0, 1.0],
        [1.3, 1.3, 0.8],
        [0.8, 1.3, 1.3],
        [1.3, 1.3 + 1e-12, 0.8],
        [1.3, 1.3 + 1e-9, 0.8],
        [1.3, 1.3 + 1e-7, 1.3 - 1e-7],
        [1.3, 1.3 + 1e-4, 0.8],
        [0.3, 1.2, 4.0],
    ],
)
def test_equal_stretches(stretches, rotate):
    """The Ogden model is equal to the analytic Neo-Hookean model for ``alpha=2``, also
    for equal and nearly equal principal stretches."""

    F = np.diag(stretches)
    if rotate:
        F = rotation @ F @ rotation.T

    x = [F.reshape(3, 3, 1, 1), None]

    model = hel.models.stretches.Ogden(mu=[1.0], alpha=[2.0])
    umat = hel.DistortionalSpace(hel.StretchesFramework(model))
    neo_hooke = fem.NeoHooke(mu=1.0)

    assert np.allclose(umat.gradient(x)[0], neo_hooke.gradient(x)[0], atol=1e-13)
    assert np.allclose(
        umat.hessian(x)[0], neo_hooke.hessian(x)[0], rtol=1e-7, atol=1e-7
    )


def test_eigenbases():
    "The hessian vs. the sum of the eigenbases for given derivatives."

    class Model:
        "Arbitrary derivatives, including all mixed second derivatives."

        def gradient(self, λ, statevars):
            return StretchesGradient(dWdλ=np.sin(λ))

        def hessian(self, λ, statevars):
            return StretchesHessian(
                d2Wdλ1dλ1=1.0 * λ[0],
                d2Wdλ2dλ2=2.0 * λ[1],
                d2Wdλ3dλ3=3.0 * λ[2],
                d2Wdλ1dλ2=0.4 * λ[0] * λ[1],
                d2Wdλ2dλ3=0.5 * λ[1] * λ[2],
                d2Wdλ1dλ3=0.6 * λ[0] * λ[2],
            )

    np.random.seed(1983)
    F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 2, 3) / 5
    C = asvoigt(np.einsum("kI...,kJ...->IJ...", F, F))

    framework = hel.StretchesFramework(Model())
    λ, M = eigh(C, fun=np.sqrt)

    h = Model().hessian(λ, None).asarray(λ[0].shape)
    h = h[[[0, 3, 5], [3, 1, 4], [5, 4, 2]]]
    g = np.sin(λ) / (2 * λ)

    expected = 0
    for a in range(3):
        expected = expected - g[a] / (2 * λ[a] ** 2) * dya(M[a], M[a])
        for b in range(3):
            expected = expected + h[a, b] / (4 * λ[a] * λ[b]) * dya(M[a], M[b])
            if a != b:
                f = (g[a] - g[b]) / (λ[a] ** 2 - λ[b] ** 2)
                expected = expected + f * cdya(M[a], M[b])

    assert np.allclose(framework.hessian(C, None), expected, rtol=1e-10)


@pytest.mark.parametrize("trax", [(), (3,), (2, 3)])
def test_eigh(trax):
    np.random.seed(921)
    A = np.random.rand(3, 3, *trax)
    A = asvoigt(A + np.swapaxes(A, 0, 1))

    w, N = eigh(A, bases=False)
    w2, M = eigh(A, fun=np.square)

    assert np.allclose(w2, w**2)
    assert np.allclose(np.einsum("a...,ai...->i...", w, M), A)
    assert np.allclose(np.einsum("ij...,aj...->ai...", astensor(A), N), w[:, None] * N)
    for a in range(3):
        assert np.allclose(astensor(M[a]), np.einsum("i...,j...->ij...", N[a], N[a]))
