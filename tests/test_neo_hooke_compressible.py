"""The compressible Neo-Hookean model in the deformation space."""

import felupe as fem
import numpy as np

import hyperelastic as hel

μ, λ = 1.3, 2.7


def material(Space=hel.DeformationSpace, **kwargs):
    model = hel.models.invariants.NeoHookeCompressible(mu=μ, lmbda=λ)
    return Space(hel.InvariantsFramework(model), **kwargs)


def deformation_gradient(dtype=float):
    rng = np.random.default_rng(7421)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.3 * rng.uniform(-1, 1, (3, 3, 4, 5))
    return F.astype(dtype)


def test_undeformed():
    "The stress-free undeformed state with the linear-elastic elasticity tensor."
    x = [np.eye(3), None]
    δ = np.eye(3)
    A = (
        λ * np.einsum("ij,kl->ijkl", δ, δ)
        + μ * np.einsum("ik,jl->ijkl", δ, δ)
        + μ * np.einsum("il,jk->ijkl", δ, δ)
    )

    assert np.allclose(material().gradient(x)[0], 0)
    assert np.allclose(material().hessian(x)[0], A)


def test_stress():
    F = deformation_gradient()
    J = np.linalg.det(F.T).T
    C = np.einsum("kI...,kJ...->IJ...", F, F)

    # closed-form stress tensors
    invC = np.linalg.inv(C.T).T
    S = μ * (np.eye(3).reshape(3, 3, 1, 1) - invC) + λ * np.log(J) * invC
    P = np.einsum("iK...,KJ...->iJ...", F, S)
    σ = np.einsum("iK...,jK...->ij...", P, F) / J

    assert np.allclose(material().gradient([F, None])[0], P)
    assert np.allclose(material(force=0).gradient([F, None])[0], S)
    assert np.allclose(material(area=None).gradient([F, None])[0], σ)


def test_felupe():
    x = [deformation_gradient(), None]
    reference = fem.NeoHookeCompressible(mu=μ, lmbda=λ)

    assert np.allclose(material().gradient(x)[0], reference.gradient(x)[0])
    assert np.allclose(material().hessian(x)[0], reference.hessian(x)[0])

    def solve(umat):
        mesh = fem.Cube(n=3)
        field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
        boundaries = fem.dof.uniaxial(field, clamped=True)
        ramp = {boundaries["move"]: fem.math.linsteps([0, 0.5], num=2)}
        solid = fem.SolidBody(umat, field)
        step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
        fem.Job(steps=[step]).evaluate(verbose=False)
        return field[0].values

    assert np.allclose(solve(material()), solve(reference))


def test_spaces():
    "The deformation is split into both spaces for the parameters of the model."
    x = [deformation_gradient(), None]

    # no effect of the volume ratio in the distortional space
    tod = hel.models.invariants.ThirdOrderDeformation(C10=μ / 2)
    neo_hooke = hel.DistortionalSpace(hel.InvariantsFramework(tod))
    umat = material(hel.DistortionalSpace)
    assert np.allclose(umat.gradient(x)[0], neo_hooke.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], neo_hooke.hessian(x)[0])

    # initial bulk modulus
    framework = material().material
    d2UdJdJ = framework._evaluate_dilatational(np.ones(1), None, hessian=True)[2]
    assert np.allclose(d2UdJdJ, λ + 2 / 3 * μ)


def test_kwargs_and_dtype():
    x = [deformation_gradient(), None]
    umat = material()
    P = umat.gradient(x)[0]
    umat.kwargs.update(mu=2 * μ, lmbda=2 * λ)
    assert np.allclose(umat.gradient(x)[0], 2 * P)

    single = material().hessian([deformation_gradient(np.float32), None])[0]
    assert single.dtype == np.float32


def test_generalized():
    "The undeformed state is only stress-free for an exponent of two."
    model = hel.models.invariants.NeoHookeCompressible(mu=μ, lmbda=λ)

    for k in [1, 2, 3]:
        framework = hel.GeneralizedInvariantsFramework(
            model, fun=hel.models.generalized.deformation, exponent=k
        )
        P = hel.DeformationSpace(framework).gradient([np.eye(3), None])[0]
        assert np.allclose(P, μ * (2 / k - k / 2) * np.eye(3))
