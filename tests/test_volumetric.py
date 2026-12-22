"""The volumetric models U(J) in the dilatational space."""

import felupe as fem
import numpy as np
import pytest
from felupe.constitution import constitutive_material

import hyperelastic as hel

vol = hel.models.volumetric
K = 20.0

MODELS = {
    "linear": lambda: vol.Linear(bulk=K),
    "simo-taylor": lambda: vol.SimoTaylor(bulk=K),
    **{
        f"seth-hill({k})": lambda k=k: vol.SethHill(bulk=K, exponent=k)
        for k in [-1.5, 0, 1 / 3, 0.5, 1, 2]
    },
}


def neo_hooke():
    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    return hel.InvariantsFramework(model)


def deformation_gradient(dtype=float):
    rng = np.random.default_rng(3512)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.3 * rng.uniform(-1, 1, (3, 3, 4, 5))
    return F.astype(dtype)


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS)
def test_derivatives(model):
    U = model()
    J, h = np.linspace(0.3, 3, 28), 1e-5

    assert np.allclose(U.dUdJ(J), (U(J + h) - U(J - h)) / (2 * h), rtol=1e-6)
    assert np.allclose(U.d2UdJdJ(J), (U.dUdJ(J + h) - U.dUdJ(J - h)) / (2 * h))

    # undeformed state
    assert np.allclose([U(1.0), U.dUdJ(1.0), U.d2UdJdJ(1.0)], [0, 0, K])

    # changed material parameters are considered
    U.kwargs["bulk"] = 2 * K
    assert U.bulk == 2 * K
    assert np.isclose(U.d2UdJdJ(1.0), 2 * K)


def test_seth_hill():
    J = np.linspace(0.3, 3, 28)

    for name in ["__call__", "dUdJ", "d2UdJdJ"]:
        seth_hill = getattr(vol.SethHill(bulk=K, exponent=1), name)(J)
        assert np.allclose(seth_hill, getattr(vol.Linear(bulk=K), name)(J))

        # no loss of significance for small exponents
        logarithmic = getattr(vol.SethHill(bulk=K, exponent=0), name)(J)
        small = getattr(vol.SethHill(bulk=K, exponent=1e-10), name)(J)
        assert np.allclose(small, logarithmic, rtol=1e-8)


def test_convexity():
    J = np.geomspace(1e-3, 1e3, 1001)

    def convex(U):
        return np.all(U.d2UdJdJ(J) >= 0)

    assert convex(vol.Linear(bulk=K))
    assert convex(vol.SimoTaylor(bulk=K))

    for k in [0.5, 0.7, 1]:
        assert convex(vol.SethHill(bulk=K, exponent=k))

    for k in [-1, 0, 0.45, 1.05, 2]:
        assert not convex(vol.SethHill(bulk=K, exponent=k))


@pytest.mark.parametrize(
    "model, kind",
    [("linear", "volume-ratio"), ("seth-hill(0)", "log")]
    + [("seth-hill(0.3333333333333333)", "stretch")],
)
def test_felupe_kinds(model, kind):
    "Compare with the volumetric material of FElupe."
    x = [deformation_gradient(), None]
    reference = fem.Volumetric(bulk=K, volumetric=kind)

    dilatational = hel.DilatationalSpace(MODELS[model]())
    assert np.allclose(dilatational.gradient(x)[0], reference.gradient(x)[0])
    assert np.allclose(dilatational.hessian(x)[0], reference.hessian(x)[0])

    distortional = hel.DistortionalSpace(neo_hooke())
    umat = distortional & dilatational
    reference = distortional & reference
    assert type(umat) is hel.DecoupledSpace
    assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0])

    # stress-free undeformed state
    assert np.allclose(umat.gradient([np.eye(3), None])[0], 0)

    # the volumetric models of FElupe
    U = fem.VolumetricStrainEnergy(bulk=K, kind=kind)
    umat = distortional & hel.DilatationalSpace(U)
    assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0])


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS)
def test_tangent(model):
    F = deformation_gradient()
    umat = hel.DecoupledSpace(neo_hooke(), model())
    A = umat.hessian([F, None])[0]
    h = 1e-6

    for k, L in np.ndindex(3, 3):
        dF = np.zeros((3, 3, 1, 1))
        dF[k, L] = h
        dP = umat.gradient([F + dF, None])[0] - umat.gradient([F - dF, None])[0]
        assert np.allclose(A[:, :, k, L], dP / (2 * h), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("model", MODELS.values(), ids=MODELS)
def test_felupe(model):
    "The models are used by the materials and solid bodies of FElupe."
    x = [deformation_gradient(), None]
    P = fem.Volumetric(volumetric=model()).gradient(x)[0]
    assert np.allclose(hel.DilatationalSpace(model()).gradient(x)[0], P)

    def solve(items):
        mesh = fem.Cube(n=3)
        field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
        boundaries = fem.dof.uniaxial(field, clamped=True)
        ramp = {boundaries["move"]: fem.math.linsteps([0, 0.5], num=2)}
        step = fem.Step(items=[items(field)], ramp=ramp, boundaries=boundaries)
        fem.Job(steps=[step]).evaluate(verbose=False)
        return field[0].values

    umat = hel.DistortionalSpace(neo_hooke())
    u = solve(
        lambda field: fem.SolidBodyNearlyIncompressible(umat, field, volumetric=model())
    )
    assert np.isclose(u.max(), 0.5)

    decoupled = umat & hel.DilatationalSpace(model())
    composite = umat & fem.Volumetric(volumetric=model())
    assert np.allclose(
        solve(lambda field: fem.SolidBody(decoupled, field)),
        solve(lambda field: fem.SolidBody(composite, field)),
    )


def test_inverted():
    "The sign of the volume ratio is considered."
    F = np.diag([1.1, 0.9, -0.8]).reshape(3, 3, 1, 1)
    J = 1.1 * 0.9 * -0.8

    reference = fem.Volumetric(bulk=K).gradient([F, None])[0]
    P = hel.DilatationalSpace(vol.Linear(bulk=K)).gradient([F, None])[0]
    assert np.allclose(P, reference)

    # Cauchy stress
    umat = hel.DilatationalSpace(vol.Linear(bulk=K), area=None)
    σ = umat.gradient([F, None])[0][..., 0, 0]
    assert np.allclose(σ, K * (J - 1) * np.eye(3))

    for U in [vol.SimoTaylor(bulk=K), vol.SethHill(bulk=K, exponent=2)]:
        umat = hel.DecoupledSpace(neo_hooke(), U)
        assert np.all(np.isnan(np.diag(umat.gradient([F, None])[0][..., 0, 0])))


def test_dtype_and_cells():
    for model in MODELS.values():
        umat = hel.DecoupledSpace(neo_hooke(), model())
        for method in [umat.gradient, umat.hessian]:
            single = method([deformation_gradient(np.float32), None])[0]
            double = method([deformation_gradient(), None])[0]
            assert single.dtype == np.float32
            assert np.allclose(single, double, atol=1e-4 * abs(double).max())

        # one value per cell
        F = deformation_gradient()
        bulk = np.linspace(1, 2, F.shape[-1])
        umat.kwargs["bulk"] = bulk
        P = umat.gradient([F, None])[0]
        umat.kwargs["bulk"] = bulk[2]
        assert np.allclose(P[..., [2]], umat.gradient([F[..., [2]], None])[0])


class NeoHooke:
    "A model with only one material parameter."

    C10 = hel.models.Parameter()

    def __init__(self, C10):
        self.C10 = C10

    def gradient(self, I1, I2, I3, statevars):
        return hel.models.InvariantsGradient(dWdI1=self.C10 * np.ones_like(I1))

    def hessian(self, I1, I2, I3, statevars):
        return hel.models.InvariantsHessian()


def test_optimize():
    "Identify the bulk modulus by compressible uniaxial and biaxial deformations."
    λ = np.linspace(1, 2, 11)
    Space = constitutive_material(hel.DistortionalSpace)

    def umat(C10, bulk):
        framework = hel.InvariantsFramework(NeoHooke(C10=C10))
        return Space(framework) & hel.DilatationalSpace(vol.SimoTaylor(bulk=bulk))

    view = umat(C10=0.5, bulk=2.0).view(ux=λ, bx=λ, ps=None, incompressible=False)
    ux, bx = [np.array([λ, force]) for _, force, _ in view.evaluate()]

    start = umat(C10=0.4, bulk=3.0)
    result = start.optimize(ux=ux, bx=bx, incompressible=False)[0]
    assert np.allclose([result.kwargs["C10"], result.kwargs["bulk"]], [0.5, 2.0])
