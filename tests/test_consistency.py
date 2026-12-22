"""Consistency of stress and elasticity tensors by finite differences."""

import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.models import InvariantsGradient, InvariantsHessian
from hyperelastic.models.generalized import deformation, strain


class InvariantsI123:
    "W = a (I1 - 3) + b (I2 - 3)^2 + c (I3 - 1)^2 + d (I1 - 3) (I3 - 1)"

    def gradient(self, I1, I2, I3, statevars):
        dWdI1 = 0.3 + 0.2 * (I3 - 1)
        dWdI2 = 0.2 * (I2 - 3)
        dWdI3 = 2 * (I3 - 1) + 0.2 * (I1 - 3)
        return InvariantsGradient(dWdI1=dWdI1, dWdI2=dWdI2, dWdI3=dWdI3)

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian(
            d2WdI2dI2=0.2 + 0 * I2, d2WdI3dI3=2 + 0 * I3, d2WdI1dI3=0.2 + 0 * I1
        )


class StrainInvariantsI123:
    "W = a J1 + b J1^2 / 2 + c J2 + d J3 (strain-based invariants)"

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient(
            dWdI1=0.5 + 0.1 * I1, dWdI2=0.2 + 0 * I2, dWdI3=0.3 + 0 * I3
        )

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian(d2WdI1dI1=0.1 + 0 * I1)


class StrainInvariantsFull:
    """W = a J1 + b J1^2 / 2 + c J2 + d J2^2 / 2 + e J3 + f J3^2 / 2
    + g J1 J2 + h J2 J3 + i J1 J3 (strain-based invariants, with all first and
    second partial derivatives, including the mixed ones)"""

    a, b, c, d, e, f, g, h, i = 0.5, 0.1, 0.2, 0.05, 0.3, 0.07, 0.04, 0.03, 0.02

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient(
            dWdI1=self.a + self.b * I1 + self.g * I2 + self.i * I3,
            dWdI2=self.c + self.d * I2 + self.g * I1 + self.h * I3,
            dWdI3=self.e + self.f * I3 + self.h * I2 + self.i * I1,
        )

    def hessian(self, I1, I2, I3, statevars):
        one = 0 * I1 + 1
        return InvariantsHessian(
            d2WdI1dI1=self.b * one,
            d2WdI2dI2=self.d * one,
            d2WdI3dI3=self.f * one,
            d2WdI1dI2=self.g * one,
            d2WdI2dI3=self.h * one,
            d2WdI1dI3=self.i * one,
        )


TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)

frameworks = {
    "invariants-tod": lambda: hel.InvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(**TOD)
    ),
    "invariants-i123": lambda: hel.InvariantsFramework(InvariantsI123()),
    "stretches-ogden": lambda: hel.StretchesFramework(
        hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0])
    ),
    "generalized-strain-tod": lambda: hel.GeneralizedInvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(**TOD, strain=True),
        fun=strain,
        exponent=1.4,
    ),
    "generalized-deformation-tod": lambda: hel.GeneralizedInvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(C10=0.5, C01=0.1, C20=-0.05),
        fun=deformation,
        exponent=1.4,
    ),
    "generalized-strain-i123": lambda: hel.GeneralizedInvariantsFramework(
        StrainInvariantsI123(), fun=strain, exponent=1.4
    ),
    "generalized-strain-full": lambda: hel.GeneralizedInvariantsFramework(
        StrainInvariantsFull(), fun=strain, exponent=1.4
    ),
    "invariants-full": lambda: hel.InvariantsFramework(StrainInvariantsFull()),
}

spaces = {
    "deformation": hel.DeformationSpace,
    "distortional": hel.DistortionalSpace,
    "dilatational": hel.DilatationalSpace,
}


def deformation_gradient():
    F = np.eye(3) + np.array([[0.1, 0.2, 0], [0, -0.1, 0.05], [0.03, 0, 0.2]])
    return F.reshape(3, 3, 1, 1)


@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_elasticity_finite_differences(space, framework):
    umat = spaces[space](frameworks[framework]())
    F = deformation_gradient()
    statevars = np.zeros(0)

    A = umat.hessian([F, statevars])[0]

    h = 1e-6
    A_fd = np.zeros_like(A)
    for k in range(3):
        for l in range(3):
            Fp = F.copy()
            Fm = F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            Pp = umat.gradient([Fp, statevars])[0]
            Pm = umat.gradient([Fm, statevars])[0]
            A_fd[:, :, k, l] = (Pp - Pm) / (2 * h)

    assert np.allclose(A, A_fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("space", spaces.keys())
def test_stress_finite_differences(space):
    "First Piola-Kirchhoff stress vs. the derivative of the strain energy function."

    def psi(C):
        I1 = np.trace(C)
        I2 = (I1**2 - np.trace(C @ C)) / 2
        return (
            TOD["C10"] * (I1 - 3)
            + TOD["C01"] * (I2 - 3)
            + TOD["C11"] * (I1 - 3) * (I2 - 3)
            + TOD["C20"] * (I1 - 3) ** 2
            + TOD["C30"] * (I1 - 3) ** 3
        )

    projections = {
        "deformation": lambda C: C,
        "distortional": lambda C: np.linalg.det(C) ** (-1 / 3) * C,
        "dilatational": lambda C: np.linalg.det(C) ** (1 / 3) * np.eye(3),
    }

    def energy(F):
        return psi(projections[space](F.T @ F))

    umat = spaces[space](frameworks["invariants-tod"]())
    F = deformation_gradient()
    P = umat.gradient([F, np.zeros(0)])[0][..., 0, 0]

    h = 1e-6
    P_fd = np.zeros((3, 3))
    for k in range(3):
        for l in range(3):
            Fp = F[..., 0, 0].copy()
            Fm = F[..., 0, 0].copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            P_fd[k, l] = (energy(Fp) - energy(Fm)) / (2 * h)

    assert np.allclose(P, P_fd, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("scale", [1.0, 1e-9])
def test_distortional_elasticity_unit_scale(scale):
    "The elasticity tensor must not depend on the unit system of the parameters."
    model = hel.models.invariants.ThirdOrderDeformation(
        C10=0.5 * scale, C20=-0.05 * scale, C30=0.02 * scale
    )
    umat = hel.DistortionalSpace(hel.InvariantsFramework(model))
    F = deformation_gradient()
    statevars = np.zeros(0)

    A = umat.hessian([F, statevars])[0]

    h = 1e-6
    A_fd = np.zeros_like(A)
    for k in range(3):
        for l in range(3):
            Fp = F.copy()
            Fm = F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            Pp = umat.gradient([Fp, statevars])[0]
            Pm = umat.gradient([Fm, statevars])[0]
            A_fd[:, :, k, l] = (Pp - Pm) / (2 * h)

    assert np.allclose(A, A_fd, rtol=1e-6, atol=1e-6 * scale)


@pytest.mark.parametrize("framework", frameworks.keys())
def test_framework_public_methods(framework):
    "The public methods of the frameworks return the same as the shared evaluation."
    material = frameworks[framework]()
    F = deformation_gradient()
    C = hel.DeformationSpace(material).kinematics([F, np.zeros(0)]).C
    statevars = np.zeros(0)

    dWdC, statevars_new = material.gradient(C, statevars)
    d2WdCdC = material.hessian(C, statevars)
    dWdC_ref, statevars_ref, d2WdCdC_ref = material._evaluate(
        C, statevars, hessian=True
    )

    assert np.allclose(dWdC, dWdC_ref)
    assert np.allclose(d2WdCdC, d2WdCdC_ref)
    assert statevars_new is statevars_ref
