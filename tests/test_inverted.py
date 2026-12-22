"""Inverted deformations, i.e. a negative determinant of the deformation gradient."""

import felupe as fem
import numpy as np
import pytest

import hyperelastic as hel


def neo_hooke():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    return hel.InvariantsFramework(model)


def ogden():
    return hel.StretchesFramework(hel.models.stretches.Ogden(mu=[1.0], alpha=[1.7]))


def decoupled(**kwargs):
    linear = hel.models.volumetric.Linear(bulk=20.0)
    return hel.DecoupledSpace(neo_hooke(), linear, **kwargs)


SPACES = {
    "deformation": lambda **kwargs: hel.DeformationSpace(neo_hooke(), **kwargs),
    "distortional": lambda **kwargs: hel.DistortionalSpace(ogden(), **kwargs),
    "dilatational": lambda **kwargs: hel.DilatationalSpace(neo_hooke(), **kwargs),
    "decoupled": decoupled,
}


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "kwargs",
    [dict(), dict(force=0), dict(area=None), dict(finalize=False), dict(parallel=True)],
)
@pytest.mark.parametrize("space", SPACES.values(), ids=SPACES)
def test_nan(space, kwargs, dtype):
    "Only the results of the inverted points are nan."
    rng = np.random.default_rng(1651)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.2 * rng.uniform(-1, 1, (3, 3, 4, 50))
    F = F.astype(dtype)

    inverted = np.zeros(F.shape[2:], dtype=bool)
    inverted[[1, 3, 3], [0, 21, 48]] = True

    G = F.copy()
    G[2, :, inverted] *= -1

    for chunksize in [None, 24]:
        umat = space(**kwargs)
        umat.chunksize = chunksize

        for method in [umat.gradient, umat.hessian]:
            expected, result = method([F, None])[0], method([G, None])[0]
            expected = np.broadcast_to(expected, (*expected.shape[:-2], 4, 50))

            assert result.dtype == dtype
            assert np.all(np.isnan(result[..., inverted]))
            assert np.allclose(result[..., ~inverted], expected[..., ~inverted])


def test_without_trailing_axes():
    umat = hel.DistortionalSpace(neo_hooke())
    F = np.diag([1.1, 0.9, 1.0])

    assert not np.any(np.isnan(umat.gradient([F, None])[0]))
    assert np.all(np.isnan(umat.gradient([-F, None])[0]))
    assert np.all(np.isnan(umat.hessian([-F, None])[0]))


def test_statevars():
    "The state variables are not changed."
    statevars = np.ones((2, 1, 1))
    F = np.diag([1.0, 1.0, -1.0]).reshape(3, 3, 1, 1)
    umat = hel.DistortionalSpace(neo_hooke())
    assert np.allclose(umat.gradient([F, statevars])[1], statevars)


@pytest.mark.filterwarnings("ignore:Matrix is exactly singular")
def test_newton():
    """The solver stops at the first inverted element. With finite values, it converges to
    a solution with an inverted element."""

    def field():
        mesh = fem.Cube(n=5)
        rng = np.random.default_rng(0)
        inside = np.all((mesh.points > 0) & (mesh.points < 1), axis=1)
        mesh.points[inside] += rng.uniform(-0.06, 0.06, (inside.sum(), 3))
        return fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])

    def solve(umat, move, **kwargs):
        u = field()
        boundaries = fem.dof.uniaxial(u, clamped=True)
        solid = fem.SolidBodyNearlyIncompressible(umat, u, bulk=5000)
        ramp = {boundaries["move"]: np.array(move)}
        step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
        fem.Job(steps=[step]).evaluate(verbose=False, **kwargs)
        return np.linalg.det(u.extract()[0].T)

    class Finite(hel.DistortionalSpace):
        "The evaluation without the check of the determinant."

        def gradient(self, x):
            return self._gradient(x)

        def hessian(self, x):
            return self._hessian(x)

    assert solve(Finite(neo_hooke()), [-0.5]).min() < 0

    with pytest.raises(fem.tools.NewtonConvergenceError):
        solve(hel.DistortionalSpace(neo_hooke()), [-0.5])
