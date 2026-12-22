"""Statements about the undeformed state in the documentation."""

import numpy as np
import pytest

import hyperelastic as hel


def initial_shear_modulus(umat):
    A = umat.hessian([np.eye(3), None])[0]
    return A[0, 1, 0, 1]


def generalized(fun, exponent, **kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(
        **kwargs, strain=fun == "strain"
    )
    return hel.GeneralizedInvariantsFramework(
        model, fun=getattr(hel.models.generalized, fun), exponent=exponent
    )


@pytest.mark.parametrize("exponent", [-1.0, 0.5, 1.0, 2.0, 4.2])
def test_initial_shear_modulus(exponent):
    C10, C01 = 0.5, 0.2

    umat = hel.DistortionalSpace(generalized("deformation", exponent, C10=C10, C01=C01))
    assert np.isclose(initial_shear_modulus(umat), 2 * (C10 + C01))

    umat = hel.DistortionalSpace(generalized("strain", exponent, C10=C10, C01=C01))
    assert np.isclose(initial_shear_modulus(umat), C10 - C01 / 2)

    # coefficients of normalization
    k = exponent
    assert np.allclose(generalized("strain", k)._normalization(), [2 / k, 1, 0])
    assert np.allclose(
        generalized("deformation", k)._normalization(), [4 / k**2, 4 / k**2, 1]
    )


def test_initial_shear_modulus_ogden():
    model = hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0])
    umat = hel.DistortionalSpace(hel.StretchesFramework(model))
    assert np.isclose(initial_shear_modulus(umat), 1.1)


def test_undeformed_stress():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    framework = hel.InvariantsFramework(model)
    x = [np.eye(3), None]

    P = hel.DeformationSpace(framework).gradient(x)[0]
    assert np.allclose(P, 2 * 0.5 * np.eye(3))
    assert np.allclose(hel.DistortionalSpace(framework).gradient(x)[0], 0)
