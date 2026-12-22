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

    data = {}
    for key, loadcase in dict(ux=hel.lab.Uniaxial(), bx=hel.lab.Biaxial()).items():
        F = loadcase.defgrad(λ)
        data[key] = [λ, loadcase.stress(F, reference.gradient([F, None])[0])]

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
