"""The decoupled space, i.e. a distortional and a dilatational space at once."""

import copy
import sys

import felupe as fem
import numpy as np
import pytest
from felupe.constitution import constitutive_material

import hyperelastic as hel
from hyperelastic.models import InvariantsGradient, InvariantsHessian

TOD = hel.models.invariants.ThirdOrderDeformation


class AllInvariants:
    "ψ = I1 I2 I3 + I2² / 2 + I3² / 2, a model with all second derivatives."

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient(dWdI1=I2 * I3, dWdI2=I1 * I3 + I2, dWdI3=I1 * I2 + I3)

    def hessian(self, I1, I2, I3, statevars):
        ones = np.ones_like(I1)
        return InvariantsHessian(
            d2WdI2dI2=ones, d2WdI3dI3=ones, d2WdI1dI2=I3, d2WdI2dI3=I1, d2WdI1dI3=I2
        )


class Constant:
    "ψ = 0, a model without any derivatives."

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient()

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian()


class PublicMethods:
    "A Total-Lagrange material formulation which only has the public methods."

    def __init__(self, framework):
        self.framework = framework
        self.x = framework.x

    def gradient(self, C, statevars):
        return self.framework.gradient(C, statevars)

    def hessian(self, C, statevars):
        return self.framework.hessian(C, statevars)


def third_order_deformation(**kwargs):
    kwargs = dict(C10=0.5, C01=0.1, C11=0.02, C20=-0.05, C30=0.02) | kwargs
    return hel.InvariantsFramework(TOD(**kwargs))


def generalized(fun, exponent):
    model = TOD(C10=0.5, C01=0.1, C11=0.02, C20=0.05, strain=fun == "strain")
    fun = getattr(hel.models.generalized, fun)
    return hel.GeneralizedInvariantsFramework(model, fun=fun, exponent=exponent)


FRAMEWORKS = {
    "invariants": third_order_deformation,
    "all-invariants": lambda: hel.InvariantsFramework(AllInvariants()),
    "constant": lambda: hel.InvariantsFramework(Constant()),
    "stretches": lambda: hel.StretchesFramework(
        hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.7, -1.5])
    ),
    "generalized-strain": lambda: generalized("strain", 1.4),
    "generalized-deformation": lambda: generalized("deformation", -0.7),
    "logarithmic": lambda: generalized("deformation", 0),
    "public-methods": lambda: PublicMethods(third_order_deformation()),
}


def deformation_gradient(ncells=5, dtype=float):
    rng = np.random.default_rng(9841)
    F = np.eye(3).reshape(3, 3, 1, 1) + 0.3 * rng.uniform(-1, 1, (3, 3, 4, ncells))
    return F.astype(dtype)


def composite(distortional, dilatational, **kwargs):
    "The reference: both spaces are evaluated on their own by FElupe."
    return fem.CompositeMaterial(
        hel.DistortionalSpace(distortional, **kwargs),
        hel.DilatationalSpace(dilatational, **kwargs),
    )


@pytest.mark.parametrize("dilatational", FRAMEWORKS.values(), ids=FRAMEWORKS)
@pytest.mark.parametrize("distortional", FRAMEWORKS.values(), ids=FRAMEWORKS)
def test_composite(distortional, dilatational):
    x = [deformation_gradient(), None]
    umat = hel.DecoupledSpace(distortional(), dilatational())
    reference = composite(distortional(), dilatational())

    assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0])


@pytest.mark.parametrize("dilatational", FRAMEWORKS.values(), ids=FRAMEWORKS)
def test_dilatational(dilatational):
    "The scalar evaluation is identical to the projection of the derivatives w.r.t. C."
    x = [deformation_gradient(), None]
    umat = hel.DilatationalSpace(dilatational())
    reference = hel.DilatationalSpace(PublicMethods(dilatational()))

    assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0])


def test_stress_and_tangent():
    "Compare with finite differences of the strain energy function and the stress."

    def energy(F):
        # Neo-Hooke (distortional) and the model with all invariants (dilatational)
        J = np.linalg.det(F.T).T
        I1 = np.einsum("iJ...,iJ...", F, F) if F.ndim == 2 else np.sum(F**2, (0, 1))
        j = J ** (2 / 3)
        o1, o2, o3 = 3 * j, 3 * j**2, j**3
        return 0.5 * (I1 / j - 3) + o1 * o2 * o3 + o2**2 / 2 + o3**2 / 2

    umat = hel.DecoupledSpace(
        distortional=hel.InvariantsFramework(TOD(C10=0.5)),
        dilatational=hel.InvariantsFramework(AllInvariants()),
    )
    F = deformation_gradient()
    P, A = umat.gradient([F, None])[0], umat.hessian([F, None])[0]
    h = 1e-5

    for i, J in np.ndindex(3, 3):
        dF = np.zeros((3, 3, 1, 1))
        dF[i, J] = h
        dW = energy(F + dF) - energy(F - dF)
        dP = umat.gradient([F + dF, None])[0] - umat.gradient([F - dF, None])[0]

        assert np.allclose(P[i, J], dW / (2 * h), rtol=1e-6, atol=1e-6)
        assert np.allclose(A[:, :, i, J], dP / (2 * h), rtol=1e-6, atol=1e-5)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(force=0),
        dict(area=None),
        dict(force=0, area=None),
        dict(finalize=False),
        dict(parallel=True),
    ],
)
def test_configurations(kwargs):
    x = [deformation_gradient(ncells=40), None]
    frameworks = third_order_deformation(), FRAMEWORKS["stretches"]()

    a = hel.DistortionalSpace(frameworks[0], **kwargs)
    b = hel.DilatationalSpace(frameworks[1], **kwargs)
    a.chunksize = 24

    reference = composite(*frameworks, **kwargs)

    for umat in [a & b, b & a]:
        assert type(umat) is hel.DecoupledSpace
        assert umat.chunksize == 24
        assert umat.parallel == kwargs.get("parallel", False)
        assert np.allclose(umat.gradient(x)[0], reference.gradient(x)[0])
        assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0])


def test_and_composite():
    "Other combinations are composite materials of FElupe."

    class DerivedSpace(hel.DistortionalSpace):
        def _gradient(self, x):
            return super()._gradient(x)

    a = hel.DistortionalSpace(third_order_deformation())
    b = hel.DilatationalSpace(third_order_deformation())

    for first, second in [
        (a, a),
        (b, b),
        (a, fem.Volumetric(bulk=50)),
        (fem.Volumetric(bulk=50), a),
        (a, hel.DilatationalSpace(b.material, area=None)),
        (a, hel.DeformationSpace(b.material)),
        (DerivedSpace(a.material), b),
        (a & b, b),
        (a, a & b),
    ]:
        assert type(first & second) is fem.CompositeMaterial

    # the chunks are deactivated if they are deactivated for one of the spaces
    b.chunksize = None
    assert (a & b).chunksize is None

    x = [deformation_gradient(), None]
    P = (a & b & a).gradient(x)[0]
    assert np.allclose(P, 2 * a.gradient(x)[0] + b.gradient(x)[0])


def test_without_felupe(monkeypatch):
    monkeypatch.setitem(sys.modules, "felupe", None)
    monkeypatch.setitem(sys.modules, "felupe.constitution", None)

    a = hel.DistortionalSpace(third_order_deformation())
    b = hel.DilatationalSpace(third_order_deformation())
    assert type(a & b) is hel.DecoupledSpace

    with pytest.raises(ImportError):
        a & a


def test_single_evaluation(monkeypatch):
    "The kinematics and the models are evaluated once."
    calls = []

    def count(cls, name):
        fun = getattr(cls, name)

        def counted(self, *args, **kwargs):
            calls.append(f"{cls.__name__}.{name}")
            return fun(self, *args, **kwargs)

        monkeypatch.setattr(cls, name, counted)

    space = hel.spaces._space.Space
    count(space, "_right_cauchy_green")
    count(space, "piola")
    count(AllInvariants, "gradient")
    count(AllInvariants, "hessian")
    count(hel.models.stretches.Ogden, "gradient")
    count(hel.models.stretches.Ogden, "hessian")

    umat = hel.DecoupledSpace(FRAMEWORKS["stretches"](), FRAMEWORKS["all-invariants"]())
    gradient = ["AllInvariants.gradient", "Ogden.gradient"]
    hessian = ["AllInvariants.hessian", "Ogden.hessian"]
    kinematics = ["Space._right_cauchy_green", "Space.piola"]

    umat.gradient([deformation_gradient(), None])
    assert sorted(calls) == sorted(gradient + kinematics)

    calls.clear()
    umat.hessian([deformation_gradient(), None])
    assert sorted(calls) == sorted(gradient + hessian + kinematics)


def test_kwargs():
    ogden = hel.models.stretches.Ogden(mu=[1.0], alpha=[1.7])
    a = hel.DistortionalSpace(hel.StretchesFramework(ogden))
    b = hel.DilatationalSpace(hel.InvariantsFramework(TOD(C10=9.0)))

    # unique names
    umat = a & b
    assert set(umat.kwargs) == {"mu", "alpha", "C10", "C01", "C11", "C20", "C30"}

    # equal names
    model = TOD(C10=0.5)
    umat = hel.DistortionalSpace(hel.InvariantsFramework(model)) & b
    names = ["C10", "C01", "C11", "C20", "C30"]
    assert set(umat.kwargs) == {
        f"{part}_{name}" for part in ["distortional", "dilatational"] for name in names
    }
    assert umat.kwargs["distortional_C10"] == 0.5
    assert umat.kwargs["dilatational_C10"] == 9.0

    umat.kwargs["distortional_C10"] = 0.6
    umat.kwargs.update(dilatational_C10=8.0)
    assert model.C10 == 0.6
    assert b.kwargs["C10"] == 8.0

    # a copy has its own parameters
    other = copy.deepcopy(umat)
    other.kwargs["distortional_C10"] = 0.7
    assert other.distortional.material.C10 == 0.7
    assert model.C10 == 0.6

    # one model for both parts
    framework = hel.InvariantsFramework(model)
    assert set(hel.DecoupledSpace(framework, framework).kwargs) == set(names)

    # an exponent is only included once per framework
    first, second = [
        hel.GeneralizedInvariantsFramework(
            TOD(C10=0.5),
            fun=hel.models.generalized.deformation,
            exponent=exponent,
            include_kwargs=True,
        )
        for exponent in [1.4, 1.6]
    ]
    umat = hel.DecoupledSpace(first, second)
    umat.kwargs["dilatational_exponent"] = 1.8
    assert first.kwargs["exponent"] == 1.4
    assert second.kwargs["exponent"] == 1.8


def test_cells():
    "Material parameters with one value per cell."
    F = deformation_gradient()
    C10 = np.linspace(1, 2, F.shape[-1])

    umat = hel.DecoupledSpace(third_order_deformation(), third_order_deformation())
    umat.kwargs["dilatational_C10"] = C10
    umat.chunksize = 4
    P = umat.gradient([F, None])[0]

    for c, value in enumerate(C10):
        umat.kwargs["dilatational_C10"] = value
        assert np.allclose(P[..., [c]], umat.gradient([F[..., [c]], None])[0])


def test_decorated():
    "The methods of FElupe are kept if one of the spaces is decorated."
    ogden = hel.models.stretches.Ogden(mu=[1.0], alpha=[1.7])
    a = constitutive_material(hel.DistortionalSpace)(hel.StretchesFramework(ogden))
    b = hel.DilatationalSpace(hel.InvariantsFramework(TOD(C10=9.0)))

    for umat in [a & b, b & a]:
        assert isinstance(umat, hel.DecoupledSpace)
        assert isinstance(umat, fem.ConstitutiveMaterial)

    λ = np.linspace(1, 2, 11)
    ux = np.array([λ, 0.6 * (λ - 1 / λ**2)])
    names = ["C10", "C01", "C11", "C20", "C30"]
    umat_new = (a & b).optimize(ux=ux, incompressible=True)[0]
    P = umat_new.gradient([np.diag([2, 0.5**0.5, 0.5**0.5]), None])[0]

    assert np.isclose(P[0, 0] - P[2, 2] * 0.5**1.5, ux[1, -1], rtol=1e-3)
    assert set(umat_new.kwargs) == {"mu", "alpha", *names}

    umat.plot(incompressible=True)
    assert not hasattr(hel.DistortionalSpace(a.material) & b, "plot")


class Softening:
    "A model with a state variable: the maximum of the first invariant."

    def __init__(self, factor):
        self.kwargs = {}
        self.factor = factor

    def gradient(self, I1, I2, I3, statevars):
        z = statevars if statevars is None else np.maximum(statevars, self.factor * I1)
        scale = 1 if z is None else z[0]
        return InvariantsGradient(dWdI1=scale * np.ones_like(I1), statevars=z)

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian()


@pytest.mark.parametrize("n", [(1, 1), (1, 0), (0, 1), (2, 1)])
def test_statevars(n):
    F = deformation_gradient()
    frameworks = [
        hel.InvariantsFramework(Softening(i + 1) if ni else TOD(C10=0.5), nstatevars=ni)
        for i, ni in enumerate(n)
    ]
    umat = hel.DecoupledSpace(*frameworks)
    reference = composite(*frameworks)
    assert umat.x[-1].shape == (sum(n),) == reference.x[-1].shape

    rng = np.random.default_rng(1)
    statevars = 3 * rng.uniform(0.5, 2.5, (sum(n), *F.shape[2:]))
    x = [F, statevars]

    for result, expected in zip(umat.gradient(x), reference.gradient(x)):
        assert np.allclose(result, expected)

    assert np.allclose(umat.hessian(x)[0], reference.hessian(x)[0])

    with pytest.raises(ValueError, match="state variables"):
        umat.gradient([F, statevars[:0]])


def test_dtype():
    umat = hel.DecoupledSpace(third_order_deformation(), FRAMEWORKS["stretches"]())

    for method in [umat.gradient, umat.hessian]:
        single = method([deformation_gradient(dtype=np.float32), None])[0]
        double = method([deformation_gradient(), None])[0]
        assert single.dtype == np.float32
        assert np.allclose(single, double, atol=1e-4 * abs(double).max())


def test_finite_element_model():
    "A solution of a finite element model, compared with the composite material."

    def solve(umat):
        mesh = fem.Cube(n=3)
        field = fem.FieldContainer([fem.Field(fem.RegionHexahedron(mesh), dim=3)])
        boundaries = fem.dof.uniaxial(field, clamped=True)
        ramp = {boundaries["move"]: fem.math.linsteps([0, 0.5], num=2)}
        solid = fem.SolidBody(umat, field)
        step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
        fem.Job(steps=[step]).evaluate(verbose=False)
        return field[0].values

    # the stress-free undeformed state: strain-based invariants
    frameworks = [
        hel.GeneralizedInvariantsFramework(
            TOD(C10=C10, strain=True),
            fun=hel.models.generalized.strain,
            exponent=0,
        )
        for C10 in [0.5, 20.0]
    ]
    umat = hel.DistortionalSpace(frameworks[0]) & hel.DilatationalSpace(frameworks[1])
    assert np.allclose(solve(umat), solve(composite(*frameworks)))
