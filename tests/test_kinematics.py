"""Kinematics and stateless evaluation of spaces and frameworks."""

import copy
import dataclasses

import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.math import astensor, det
from hyperelastic.models.generalized import strain


def deformation_gradients():
    F1 = np.eye(3) + np.array([[0.1, 0.2, 0], [0, -0.1, 0.05], [0.03, 0, 0.2]])
    F2 = np.eye(3) + np.array([[-0.05, 0.1, 0.02], [0.1, 0.15, 0], [0, 0.04, -0.1]])
    return F1.reshape(3, 3, 1, 1), F2.reshape(3, 3, 1, 1)


class Counter:
    "A wrapper which counts the calls of the gradient and the hessian of a model."

    def __init__(self, model):
        self.model = model
        self.ngradient = 0
        self.nhessian = 0

    def gradient(self, *args):
        self.ngradient += 1
        return self.model.gradient(*args)

    def hessian(self, *args):
        self.nhessian += 1
        return self.model.hessian(*args)


TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)

frameworks = {
    "invariants": lambda m: hel.InvariantsFramework(m),
    "stretches": lambda m: hel.StretchesFramework(m),
    "generalized": lambda m: hel.GeneralizedInvariantsFramework(
        m, fun=strain, exponent=1.4
    ),
}

models = {
    "invariants": lambda: hel.models.invariants.ThirdOrderDeformation(**TOD),
    "stretches": lambda: hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0]),
    "generalized": lambda: hel.models.invariants.ThirdOrderDeformation(
        **TOD, strain=True
    ),
}

spaces = {
    "deformation": hel.DeformationSpace,
    "distortional": hel.DistortionalSpace,
    "dilatational": hel.DilatationalSpace,
}


def test_kinematics_spaces():
    F = deformation_gradients()[0]
    x = [F, np.zeros(0)]
    C = np.einsum("kI...,kJ...->IJ...", F, F)
    J = np.linalg.det(F[..., 0, 0])

    material = frameworks["invariants"](models["invariants"]())

    k = hel.DeformationSpace(material).kinematics(x)
    assert isinstance(k, hel.spaces.DeformationKinematics)
    assert np.allclose(astensor(k.C), C)

    k = hel.DistortionalSpace(material).kinematics(x)
    assert isinstance(k, hel.spaces.DistortionalKinematics)
    assert np.allclose(k.I3, J**2)
    assert np.allclose(det(k.Cu), 1)
    assert np.allclose(astensor(k.Cu), J ** (-2 / 3) * C)
    assert np.allclose(
        np.einsum("IJ...,JK...->IK...", astensor(k.invC), C)[..., 0, 0], np.eye(3)
    )

    k = hel.DilatationalSpace(material).kinematics(x)
    assert isinstance(k, hel.spaces.DilatationalKinematics)
    assert np.allclose(astensor(k.Co)[..., 0, 0], J ** (2 / 3) * np.eye(3))


def test_kinematics_frameworks():
    F = deformation_gradients()[0]
    material = frameworks["invariants"](models["invariants"]())
    C = hel.DeformationSpace(material).kinematics([F, np.zeros(0)]).C
    Ct = astensor(C)[..., 0, 0]
    statevars = np.zeros(0)

    k = frameworks["invariants"](models["invariants"]()).kinematics(C, statevars)
    assert isinstance(k, hel.frameworks.InvariantsKinematics)
    assert np.allclose(k.I1, np.trace(Ct))
    assert np.allclose(k.I2, (np.trace(Ct) ** 2 - np.trace(Ct @ Ct)) / 2)
    assert np.allclose(k.I3, np.linalg.det(Ct))
    assert np.allclose(
        astensor(k.dI3dC)[..., 0, 0], np.linalg.det(Ct) * np.linalg.inv(Ct)
    )

    k = frameworks["stretches"](models["stretches"]()).kinematics(C, statevars)
    assert isinstance(k, hel.frameworks.StretchesKinematics)
    assert np.allclose(np.sort(k.λ[:, 0, 0] ** 2), np.linalg.eigvalsh(Ct))
    assert np.allclose(astensor(np.sum(k.λ[:, None] ** 2 * k.M, axis=0)), astensor(C))

    k = frameworks["generalized"](models["generalized"]()).kinematics(C, statevars)
    assert isinstance(k, hel.frameworks.GeneralizedInvariantsKinematics)
    assert isinstance(k, hel.frameworks.StretchesKinematics)
    assert np.allclose(k.E, (k.λ**1.4 - 1) / 1.4)


@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_kinematics_frozen(space, framework):
    umat = spaces[space](frameworks[framework](models[framework]()))
    x = [deformation_gradients()[0], np.zeros(0)]

    k = umat.kinematics(x)
    with pytest.raises(dataclasses.FrozenInstanceError):
        k.C = None

    k = umat.material.kinematics(k.C, x[-1])
    with pytest.raises(dataclasses.FrozenInstanceError):
        k.C = None


@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_stateless(space, framework):
    "Results don't depend on previous calls and no attributes are written."

    F1, F2 = deformation_gradients()
    x1, x2 = [F1, np.zeros(0)], [F2, np.zeros(0)]

    umat = spaces[space](frameworks[framework](models[framework]()))
    P1 = umat.gradient(x1)[0]
    A1 = umat.hessian(x1)[0]

    state_space = copy.copy(vars(umat))
    state_framework = copy.copy(vars(umat.material))

    # interleaved evaluations with another deformation gradient
    umat.gradient(x2)
    assert np.allclose(umat.hessian(x1)[0], A1)
    umat.hessian(x2)
    assert np.allclose(umat.gradient(x1)[0], P1)

    assert vars(umat).keys() == state_space.keys()
    assert vars(umat.material).keys() == state_framework.keys()


@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_number_of_model_evaluations(space, framework):
    "The hessian of a space evaluates the gradient of the model only once."

    model = Counter(models[framework]())
    umat = spaces[space](frameworks[framework](model))
    x = [deformation_gradients()[0], np.zeros(0)]

    umat.gradient(x)
    assert (model.ngradient, model.nhessian) == (1, 0)

    umat.hessian(x)
    assert (model.ngradient, model.nhessian) == (2, 1)


def test_material_with_public_methods_only():
    "Spaces also work with materials which only provide gradient() and hessian()."

    class PublicOnly:
        def __init__(self, material):
            self.material = material
            self.x = material.x

        def gradient(self, C, statevars):
            return self.material.gradient(C, statevars)

        def hessian(self, C, statevars):
            return self.material.hessian(C, statevars)

    x = [deformation_gradients()[0], np.zeros(0)]

    for space in spaces.values():
        umat = space(frameworks["invariants"](models["invariants"]()))
        umat_public = space(
            PublicOnly(frameworks["invariants"](models["invariants"]()))
        )

        assert np.allclose(umat_public.gradient(x)[0], umat.gradient(x)[0])
        assert np.allclose(umat_public.hessian(x)[0], umat.hessian(x)[0])
