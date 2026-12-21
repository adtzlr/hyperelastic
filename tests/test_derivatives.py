"""Named derivatives of the material models."""

import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic.models import (
    InvariantsGradient,
    InvariantsHessian,
    StretchesGradient,
    StretchesHessian,
)


def deformation_gradient():
    F = np.eye(3) + np.array([[0.1, 0.2, 0], [0, -0.1, 0.05], [0.03, 0, 0.2]])
    return [F.reshape(3, 3, 1, 1), np.zeros(0)]


class InvariantsModel:
    "W = a (I1 - 3) + c (I3 - 1)^2 + d (I1 - 3) (I3 - 1)"

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient(
            dWdI1=0.3 + 0.2 * (I3 - 1), dWdI3=2 * (I3 - 1) + 0.2 * (I1 - 3)
        )

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian(d2WdI3dI3=2 + 0 * I3, d2WdI1dI3=0.2 + 0 * I1)


class InvariantsModelTuple(InvariantsModel):
    "The same model, but the derivatives are returned as (deprecated) tuples."

    def gradient(self, I1, I2, I3, statevars):
        g = super().gradient(I1, I2, I3, statevars)
        return g.dWdI1, None, g.dWdI3, statevars

    def hessian(self, I1, I2, I3, statevars):
        h = super().hessian(I1, I2, I3, statevars)
        return None, None, h.d2WdI3dI3, None, None, h.d2WdI1dI3


class StretchesModelTuple:
    "Ogden with derivatives returned as (deprecated) tuples."

    def __init__(self):
        self.model = hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0])

    def gradient(self, λ, statevars):
        return self.model.gradient(λ, statevars).dWdλ, statevars

    def hessian(self, λ, statevars):
        h = self.model.hessian(λ, statevars)
        return h.d2Wdλ1dλ1, h.d2Wdλ2dλ2, h.d2Wdλ3dλ3, None, None, None


class StatevarsModel(InvariantsModel):
    "Returns updated state variables."

    def gradient(self, I1, I2, I3, statevars):
        g = super().gradient(I1, I2, I3, statevars)
        return InvariantsGradient(dWdI1=g.dWdI1, dWdI3=g.dWdI3, statevars=statevars + 1)


def test_fields_keyword_only_and_frozen():
    with pytest.raises(TypeError):
        InvariantsGradient(1.0)

    g = InvariantsGradient(dWdI3=1.0)
    assert g.dWdI1 is None and g.dWdI2 is None and g.statevars is None

    with pytest.raises(Exception):
        g.dWdI1 = 1.0

    h = StretchesHessian(d2Wdλ1dλ1=1.0, d2Wdλ1dλ3=np.ones((2, 3)))
    a = h.asarray((2, 3))
    assert a.shape == (6, 2, 3)
    assert np.allclose(a[[0, 5]], 1) and np.allclose(a[1:5], 0)

    assert StretchesGradient(dWdλ=[1.0, 2.0, 3.0]).statevars is None


@pytest.mark.parametrize(
    "space", [hel.DeformationSpace, hel.DistortionalSpace, hel.DilatationalSpace]
)
def test_deprecated_tuples(space):
    x = deformation_gradient()

    umat = space(hel.InvariantsFramework(InvariantsModel()))
    P, A = umat.gradient(x)[0], umat.hessian(x)[0]

    umat = space(hel.InvariantsFramework(InvariantsModelTuple()))
    with pytest.warns(DeprecationWarning):
        assert np.allclose(umat.gradient(x)[0], P)
    with pytest.warns(DeprecationWarning):
        assert np.allclose(umat.hessian(x)[0], A)

    ogden = hel.models.stretches.Ogden(mu=[1.0, 0.1], alpha=[1.5, -2.0])
    umat = space(hel.StretchesFramework(ogden))
    P, A = umat.gradient(x)[0], umat.hessian(x)[0]

    umat = space(hel.StretchesFramework(StretchesModelTuple()))
    with pytest.warns(DeprecationWarning):
        assert np.allclose(umat.gradient(x)[0], P)
    with pytest.warns(DeprecationWarning):
        assert np.allclose(umat.hessian(x)[0], A)


def test_inconsistent_hessian():
    class Inconsistent(InvariantsModel):
        "Provides d2W/dI3dI3 without dW/dI3."

        def gradient(self, I1, I2, I3, statevars):
            return InvariantsGradient(dWdI1=0.3 + 0 * I1)

    x = deformation_gradient()

    for framework in [
        hel.InvariantsFramework(Inconsistent()),
        hel.GeneralizedInvariantsFramework(
            Inconsistent(), fun=hel.models.generalized.strain, exponent=1.4
        ),
    ]:
        umat = hel.DeformationSpace(framework)
        umat.gradient(x)

        with pytest.raises(ValueError, match="dWdI3"):
            umat.hessian(x)


def test_statevars():
    x = deformation_gradient()
    x[-1] = np.zeros(2)

    umat = hel.DeformationSpace(hel.InvariantsFramework(InvariantsModel()))
    assert np.allclose(umat.gradient(x)[-1], 0)

    umat = hel.DeformationSpace(hel.InvariantsFramework(StatevarsModel()))
    assert np.allclose(umat.gradient(x)[-1], 1)
