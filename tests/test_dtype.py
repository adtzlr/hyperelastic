"""The dtype of the deformation gradient is preserved."""

import felupe as fem
import mpmath
import numpy as np
import pytest

import hyperelastic as hel
import hyperelastic.math as hm

TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)


def invariants(**kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(**kwargs)
    return hel.InvariantsFramework(model)


frameworks = {
    "neo-hooke": lambda: invariants(C10=0.5),
    "third-order-deformation": lambda: invariants(**TOD),
    # e.g. the results of an optimization
    "double-precision-parameters": lambda: invariants(
        **{key: np.float64(value) for key, value in TOD.items()}
    ),
    "ogden": lambda: hel.StretchesFramework(
        hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0])
    ),
    "generalized": lambda: hel.GeneralizedInvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(**TOD, strain=True),
        fun=hel.models.generalized.strain,
        exponent=1.4,
    ),
    "torch": lambda: hel.InvariantsFramework(
        hel.models.invariants.TorchModel(
            lambda I1, I2, I3: 0.5 * (I1 - 3) + 0.1 * (I1 - 3) * (I2 - 3)
        )
    ),
}

spaces = {
    "deformation": hel.DeformationSpace,
    "distortional": hel.DistortionalSpace,
    "dilatational": hel.DilatationalSpace,
}


@pytest.mark.parametrize("force, area", [(None, 0), (None, None), (0, 0), (0, None)])
@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_spaces(framework, space, force, area):
    np.random.seed(7612)
    F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 8, 20) / 5
    F = F.astype(np.float32)

    umat = spaces[space](frameworks[framework](), force=force, area=area)

    P32 = umat.gradient([F, None])[0]
    A32 = umat.hessian([F, None])[0]
    P64 = umat.gradient([F.astype(np.float64), None])[0]
    A64 = umat.hessian([F.astype(np.float64), None])[0]

    assert P32.dtype == A32.dtype == np.float32
    assert P64.dtype == A64.dtype == np.float64

    assert np.allclose(P32, P64, rtol=0, atol=1e-5 * np.abs(A64).max())
    assert np.allclose(A32, A64, rtol=0, atol=1e-4 * np.abs(A64).max())


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_nearly_equal_stretches(dtype):
    """The difference quotient of the stretch-based framework and its limit vs. a
    reference with high precision. The loss of significance is limited."""

    mu, alpha = [1.0, 0.1], [1.5, -2.0]
    model = hel.models.stretches.Ogden(mu=mu, alpha=alpha)
    umat = hel.DeformationSpace(hel.StretchesFramework(model), finalize=False)

    def dWdλ2(λ2):
        "The derivative of the strain energy function w.r.t. a squared stretch."
        λ = mpmath.sqrt(λ2)
        return sum(m / mpmath.mpf(a) * λ ** (a - 2) for m, a in zip(mu, alpha))

    for difference in [0, *10.0 ** np.arange(-14, 0)]:
        F = np.diag([1.3, 1.3 + difference, 0.8]).astype(dtype)
        C4 = umat.hessian([F, None])[0]

        with mpmath.workdps(50):
            a, b = [mpmath.mpf(float(λ)) ** 2 for λ in F.diagonal()[:2]]
            if a == b:
                expected = 2 * mpmath.diff(dWdλ2, a)
            else:
                expected = 2 * (dWdλ2(a) - dWdλ2(b)) / (a - b)

        # the shear component of the axes with nearly equal stretches
        assert C4.dtype == dtype
        assert np.isclose(
            C4[3, 3], float(expected), rtol=10 * np.sqrt(np.finfo(dtype).eps), atol=0
        )


def test_math():
    np.random.seed(18)
    A = np.random.rand(3, 3, 4)
    A = (A + np.swapaxes(A, 0, 1)).astype(np.float32)
    a = hm.asvoigt(A)
    a4 = hm.dya(a, a)

    results = [
        hm.astensor(a),
        a4,
        hm.asvoigt(hm.astensor(a4, mode=4), mode=4),
        hm.det(a),
        hm.dev(a),
        hm.dot(a, a),
        hm.eye(a),
        hm.inv(a),
        hm.trace(a),
        hm.cdya(a, a),
        hm.cdya_ik(a, a),
        hm.ddot(a, a),
        hm.ddot(a, a4, mode=(2, 4)),
        hm.ddot(a4, a, mode=(4, 2)),
        hm.ddot(a4, a4, mode=(4, 4)),
        *hm.eigh(a),
    ]
    assert all(result.dtype == np.float32 for result in results)

    # integers
    assert hm.eye(np.ones(6, dtype=int)).dtype == np.float64


def test_finite_element():
    "A model of FElupe in single-precision."

    region = fem.RegionHexahedron(fem.Cube(n=3)).astype(np.float32)
    field = fem.FieldContainer([fem.Field(region, dim=3, dtype=np.float32)])
    boundaries = fem.dof.uniaxial(field, clamped=True, return_loadcase=False)

    umat = hel.DistortionalSpace(frameworks["ogden"]())
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=50)
    step = fem.Step(
        items=[solid],
        ramp={boundaries["move"]: fem.math.linsteps([0, 1], num=3)},
        boundaries=boundaries,
    )
    fem.Job(steps=[step]).evaluate(verbose=0)

    assert solid.results.stress[0].dtype == np.float32
    assert solid.assemble.matrix().dtype == np.float32
