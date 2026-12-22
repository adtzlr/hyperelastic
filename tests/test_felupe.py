"""Compatibility with FElupe, i.e. the solid bodies and the composite materials."""

import felupe as fem
import numpy as np
import pytest

import hyperelastic as hel


def field():
    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])

    X = mesh.points
    field[0].values[:] = 0.1 * X[:, [1, 2, 0]] * X

    return field


def distortional():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5, C20=-0.05, C30=0.02)
    return hel.DistortionalSpace(hel.InvariantsFramework(model))


def dilatational():
    model = hel.models.invariants.ThirdOrderDeformation(C10=10, C20=1)
    return hel.DilatationalSpace(hel.InvariantsFramework(model))


def assemble(umat, field):
    solid = fem.SolidBody(umat, field)
    return solid.assemble.vector(), solid.assemble.matrix()


def test_kwargs():
    assert distortional().kwargs == dict(C10=0.5, C01=0, C11=0, C20=-0.05, C30=0.02)

    ogden = hel.models.stretches.Ogden(mu=[1.0], alpha=[2.0])
    umat = hel.DeformationSpace(hel.StretchesFramework(ogden))
    assert umat.kwargs == dict(mu=[1.0], alpha=[2.0])

    tod = hel.models.invariants.ThirdOrderDeformation(C10=0.5, strain=True)
    framework = hel.GeneralizedInvariantsFramework(
        tod, fun=hel.models.generalized.strain, exponent=1.4
    )
    assert hel.DistortionalSpace(framework).kwargs["C10"] == 0.5


@pytest.mark.parametrize(
    "composite",
    [
        lambda a, b: fem.CompositeMaterial(a, b),
        lambda a, b: a & b,
        lambda a, b: b & a,
    ],
)
def test_composite_volumetric(composite):
    u = field()
    volumetric = fem.Volumetric(bulk=5000)
    umat = composite(distortional(), volumetric)

    r, K = assemble(umat, u)
    r1, K1 = assemble(distortional(), u)
    r2, K2 = assemble(volumetric, u)

    assert np.allclose(r.toarray(), (r1 + r2).toarray())
    assert np.allclose(K.toarray(), (K1 + K2).toarray())


def test_composite_spaces():
    u = field()
    umat = distortional() & dilatational()

    r, K = assemble(umat, u)
    r1, K1 = assemble(distortional(), u)
    r2, K2 = assemble(dilatational(), u)

    assert np.allclose(r.toarray(), (r1 + r2).toarray())
    assert np.allclose(K.toarray(), (K1 + K2).toarray())


def test_chunks_parallel():
    "The assembled vector and matrix don't depend on the chunks and the threads."
    u = field()

    umat = distortional()
    umat.chunksize = None
    r, K = assemble(umat, u)

    for parallel in [False, True]:
        umat = hel.DistortionalSpace(distortional().material, parallel=parallel)
        umat.chunksize = 24
        r1, K1 = assemble(umat, u)

        assert np.allclose(r1.toarray(), r.toarray())
        assert np.allclose(K1.toarray(), K.toarray())


def test_solid_body_nearly_incompressible():
    u = field()
    solid = fem.SolidBodyNearlyIncompressible(distortional(), u, bulk=5000)
    assert solid.assemble.matrix().shape == (u[0].values.size,) * 2
