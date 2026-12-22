"""The material parameters are only stored in the ``kwargs`` of the models."""

import copy

import felupe as fem
import numpy as np
import pytest
from felupe.constitution import constitutive_material

import hyperelastic as hel

TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)
OGDEN = dict(mu=[1.0, 0.1], alpha=[1.5, -2.0])


def third_order_deformation(**kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(**kwargs)
    return hel.DistortionalSpace(hel.InvariantsFramework(model))


def ogden(**kwargs):
    model = hel.models.stretches.Ogden(**kwargs)
    return hel.DistortionalSpace(hel.StretchesFramework(model))


def deformation_gradient(ncells=3):
    np.random.seed(4651)
    F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 2, ncells) / 5
    return [F, np.zeros((0, 2, ncells))]


def force(umat, λ1, λ2, λ3):
    """The force per undeformed area of an incompressible deformation. The third
    direction is traction-free."""

    F = np.zeros((3, 3, 1, len(λ1)))
    F[0, 0], F[1, 1], F[2, 2] = λ1, λ2, λ3
    P = umat.gradient([F, None])[0]

    return (P[0, 0] - P[2, 2] * λ3 / λ1).ravel()


def test_attributes():
    model = hel.models.invariants.ThirdOrderDeformation(**TOD)
    assert model.kwargs == TOD
    assert {name: getattr(model, name) for name in TOD} == TOD

    model.C10 = 0.3
    assert model.kwargs["C10"] == 0.3

    # a copy has its own parameters
    other = copy.deepcopy(model)
    other.kwargs["C10"] = 0.7
    assert (model.C10, other.C10) == (0.3, 0.7)

    assert isinstance(
        hel.models.invariants.ThirdOrderDeformation.C10,
        hel.models._parameters.Parameter,
    )


@pytest.mark.parametrize(
    "umat, new",
    [
        (lambda: third_order_deformation(C10=1.0), TOD),
        (lambda: ogden(mu=[2.0, 0.5], alpha=[2.0, -1.0]), OGDEN),
        (lambda: ogden(mu=[2.0], alpha=[2.0]), dict(mu=1.0, alpha=1.5)),
    ],
)
def test_update_kwargs(umat, new):
    "Changed ``kwargs`` of a space are considered by the model."
    x = deformation_gradient()

    umat = umat()
    umat.kwargs.update(new)

    create = third_order_deformation if "C10" in new else ogden
    expected = create(**new)

    assert np.allclose(umat.gradient(x)[0], expected.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], expected.hessian(x)[0])


@pytest.mark.parametrize("name", TOD.keys())
def test_parameters_per_cell(name):
    "One value per cell gives the same results as the evaluation of each cell."
    F, statevars = deformation_gradient(ncells=3)
    values = np.array([0.0, 0.1, 0.2])

    umat = third_order_deformation(**{**TOD, name: values})
    P = umat.gradient([F, statevars])[0]
    A = umat.hessian([F, statevars])[0]

    for c, value in enumerate(values):
        x = [F[..., [c]], statevars[..., [c]]]
        umat = third_order_deformation(**{**TOD, name: value})
        assert np.allclose(P[..., [c]], umat.gradient(x)[0])
        assert np.allclose(A[..., [c]], umat.hessian(x)[0])


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize(
    "create, initial, expected",
    [
        (third_order_deformation, dict(C10=1.0), dict(C10=0.3, C01=0.1)),
        (ogden, dict(mu=[1.0], alpha=[2.5]), dict(mu=[0.8], alpha=[1.7])),
        (
            ogden,
            dict(mu=[1.0, 0.2], alpha=[1.5, -1.5]),
            dict(mu=[0.8, 0.1], alpha=[1.7, -2.0]),
        ),
    ],
)
def test_optimize_felupe(composite, create, initial, expected):
    "FElupe optimizes the parameters by an update of the ``kwargs``."
    λ = np.linspace(0.6, 2.5, 30)
    reference = create(**expected)

    data = dict(
        ux=[λ, force(reference, λ, 1 / np.sqrt(λ), 1 / np.sqrt(λ))],
        bx=[λ, force(reference, λ, λ, 1 / λ**2)],
    )

    umat = create(**initial)

    if composite:
        umat = umat & fem.Volumetric(bulk=50)
    else:
        umat = constitutive_material(type(umat))(umat.material)

    initial_kwargs = copy.deepcopy(umat.kwargs)
    umat_new, res = umat.optimize(incompressible=True, **data)

    assert res.nfev > 1
    assert res.cost < 1e-8
    assert umat.kwargs == initial_kwargs

    parameters = {k: v for k, v in umat_new.kwargs.items() if k != "bulk"}
    x = deformation_gradient()
    P = create(**parameters).gradient(x)[0]
    assert np.allclose(P, reference.gradient(x)[0], rtol=1e-3, atol=1e-3)


def generalized(exponent, include_kwargs=False, fun="deformation", **kwargs):
    model = hel.models.invariants.ThirdOrderDeformation(
        **kwargs, strain=fun == "strain"
    )
    framework = hel.GeneralizedInvariantsFramework(
        model,
        fun=getattr(hel.models.generalized, fun),
        exponent=exponent,
        include_kwargs=include_kwargs,
    )
    return hel.DistortionalSpace(framework)


@pytest.mark.parametrize("fun", ["strain", "deformation"])
def test_exponent_kwargs(fun):
    "The exponent is optionally included in the ``kwargs`` of the space."

    x = deformation_gradient()

    umat = generalized(1.4, fun=fun, **TOD)
    assert umat.kwargs == TOD

    umat = generalized(1.4, fun=fun, include_kwargs=True, **TOD)
    assert umat.kwargs == {**TOD, "exponent": 1.4}
    assert len(umat.kwargs) == 6
    assert list(umat.kwargs) == [*TOD, "exponent"]

    # the changed values are considered by the model and the framework
    umat.kwargs.update(C10=0.7, exponent=2.5)
    expected = generalized(2.5, fun=fun, **{**TOD, "C10": 0.7})

    assert umat.material.kwargs == {"exponent": 2.5}
    assert umat.material.material.kwargs == {**TOD, "C10": 0.7}
    assert np.allclose(umat.gradient(x)[0], expected.gradient(x)[0])
    assert np.allclose(umat.hessian(x)[0], expected.hessian(x)[0])

    # a copy has its own parameters
    other = copy.deepcopy(umat)
    other.kwargs["exponent"] = 1.0
    assert other.material.kwargs == {"exponent": 1.0}
    assert umat.kwargs["exponent"] == 2.5

    with pytest.raises(KeyError):
        umat.kwargs["k"] = 1.0

    with pytest.raises(TypeError):
        del umat.kwargs["exponent"]


def test_exponent_not_unique():
    "A parameter of the model must not have the same name."

    model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    model.kwargs["exponent"] = 1.0
    framework = hel.GeneralizedInvariantsFramework(
        model, fun=hel.models.generalized.strain, exponent=1.4, include_kwargs=True
    )

    with pytest.raises(ValueError, match="exponent"):
        hel.DistortionalSpace(framework)


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("include_kwargs", [False, True])
def test_optimize_exponent(include_kwargs, composite):
    "The exponent is only fitted by FElupe if it is included in the ``kwargs``."

    λ = np.linspace(0.6, 2.5, 30)
    reference = generalized(1.4, C10=0.3)
    data = dict(
        ux=[λ, force(reference, λ, 1 / np.sqrt(λ), 1 / np.sqrt(λ))],
        bx=[λ, force(reference, λ, λ, 1 / λ**2)],
    )

    umat = generalized(2.0, C10=0.5, include_kwargs=include_kwargs)
    if composite:
        umat = umat & fem.Volumetric(bulk=50)
        space = umat.materials[0]
    else:
        umat = space = constitutive_material(hel.DistortionalSpace)(umat.material)

    umat_new, res = umat.optimize(incompressible=True, **data)

    # the initial material is unchanged
    assert space.material.kwargs == {"exponent": 2.0}

    if include_kwargs:
        assert res.cost < 1e-8
        assert np.isclose(umat_new.kwargs["exponent"], 1.4, rtol=1e-3)
        assert np.isclose(umat_new.kwargs["C10"], 0.3, rtol=1e-3)
    else:
        assert res.cost > 1e-3
        assert "exponent" not in umat_new.kwargs


def test_plot_felupe():
    "The decorated spaces provide the tools of FElupe."

    umat = constitutive_material(hel.DistortionalSpace)(ogden(**OGDEN).material)
    ax = umat.plot(incompressible=True)

    assert len(ax.lines) >= 3
    assert umat.is_stable(deformation_gradient()).shape == (2, 3)


class NeoHooke:
    "A user-defined model without explicitly created ``kwargs``."

    mu = hel.models.Parameter()

    def __init__(self, mu):
        self.mu = mu

    def gradient(self, I1, I2, I3, statevars):
        return hel.models.InvariantsGradient(dWdI1=self.mu / 2 * np.ones_like(I1))

    def hessian(self, I1, I2, I3, statevars):
        return hel.models.InvariantsHessian()


def test_user_defined_model():
    model, other = NeoHooke(mu=1.0), NeoHooke(mu=2.0)

    # the kwargs are not shared between the instances
    assert model.kwargs == {"mu": 1.0}
    assert other.kwargs == {"mu": 2.0}

    DistortionalSpace = constitutive_material(hel.DistortionalSpace)
    umat = DistortionalSpace(hel.InvariantsFramework(model))

    λ = np.linspace(1, 2, 11)
    ux = np.array([λ, 0.6 * (λ - 1 / λ**2)])
    umat_new = umat.optimize(ux=ux, incompressible=True)[0]

    assert np.isclose(umat_new.kwargs["mu"], 0.6)
