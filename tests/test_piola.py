"""Transformation of the stress and elasticity tensors between configurations."""

import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.math import astensor

models = {
    # constant derivatives, i.e. arrays which must be broadcasted
    "neo-hooke": dict(C10=0.5),
    "third-order-deformation": dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02),
}

spaces = {
    "deformation": hel.DeformationSpace,
    "distortional": hel.DistortionalSpace,
    "dilatational": hel.DilatationalSpace,
}


def deformation_gradient(*trax):
    np.random.seed(2371)
    return (np.eye(3) + np.random.rand(*trax[::-1], 3, 3) / 5).T


def create(model, space, **kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(**models[model])
    return spaces[space](hel.InvariantsFramework(model), **kwargs)


@pytest.mark.parametrize("trax", [(), (3,), (2, 3)])
@pytest.mark.parametrize("area", [0, None])
@pytest.mark.parametrize("force", [0, None])
@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("model", models.keys())
def test_configurations(model, space, force, area, trax):
    """All configurations vs. the explicit transformation of the second Piola-Kirchhoff
    stress and the Total-Lagrangian elasticity tensor."""

    F = deformation_gradient(*trax)
    J = np.linalg.det(F.T).T
    invF = np.linalg.inv(F.T).T

    # no transformation
    umat = create(model, space, finalize=False)
    S = astensor(umat.gradient([F, None])[0])
    C4 = astensor(umat.hessian([F, None])[0], mode=4)

    if trax == ():
        S, C4 = S.reshape(3, 3), C4.reshape(3, 3, 3, 3)

    # elasticity tensor associated to the first Piola-Kirchhoff stress tensor
    P = np.einsum("iI...,IJ...->iJ...", F, S)
    A4 = np.einsum("iI...,kK...,IJKL...->iJkL...", F, F, C4)
    A4 = A4 + np.einsum("ik,JL...->iJkL...", np.eye(3), S)

    if force == 0:
        P = np.einsum("Ii...,iJ...->IJ...", invF, P)
        A4 = np.einsum("Ii...,Kk...,iJkL...->IJKL...", invF, invF, A4)

    if area is None:
        P = np.einsum("jJ...,iJ...->ij...", F, P) / J
        A4 = np.einsum("jJ...,lL...,iJkL...->ijkl...", F, F, A4) / J

    umat = create(model, space, force=force, area=area)
    stress = umat.gradient([F, None])[0]
    elasticity = umat.hessian([F, None])[0]

    assert np.allclose(stress, P, rtol=1e-12, atol=1e-12)
    assert np.allclose(elasticity, A4, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("area", [0, None])
@pytest.mark.parametrize("force", [0, None])
def test_optional_arguments(force, area):
    "The determinant and the inverse are evaluated if they are not given."

    F = deformation_gradient(2, 3)
    umat = create("third-order-deformation", "distortional", force=force, area=area)

    k = umat.kinematics([F, None])
    np.random.seed(823)
    S = np.random.rand(6, 2, 3)
    C4 = np.random.rand(6, 6, 2, 3)
    detF = np.sqrt(k.I3)
    copies = F.copy(), S.copy(), C4.copy()

    assert np.allclose(umat.piola(F, S), umat.piola(F, S, detF=detF))
    assert np.allclose(
        umat.piola(F, S, C4=C4), umat.piola(F, S, detF=detF, C4=C4, invC=k.invC)
    )

    # the arguments are not modified
    for array, copy in zip([F, S, C4], copies):
        assert np.array_equal(array, copy)
