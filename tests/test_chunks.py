"""Evaluation of the spaces in chunks of cells."""

import threading

import numpy as np
import pytest

import hyperelastic as hel
from hyperelastic._chunks import evaluate_chunks
from hyperelastic.models import InvariantsGradient, InvariantsHessian
from hyperelastic.models.generalized import strain

TOD = dict(C10=0.5, C01=0.1, C11=0.05, C20=-0.05, C30=0.02)
OGDEN = dict(mu=[1.0, 0.1], alpha=[1.5, -2.0])

frameworks = {
    "neo-hooke": lambda: hel.InvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    ),
    "invariants": lambda: hel.InvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(**TOD)
    ),
    "stretches": lambda: hel.StretchesFramework(hel.models.stretches.Ogden(**OGDEN)),
    "generalized": lambda: hel.GeneralizedInvariantsFramework(
        hel.models.invariants.ThirdOrderDeformation(**TOD, strain=True),
        fun=strain,
        exponent=1.4,
    ),
}

spaces = {
    "deformation": hel.DeformationSpace,
    "distortional": hel.DistortionalSpace,
    "dilatational": hel.DilatationalSpace,
}


def deformation_gradient(*trax):
    np.random.seed(8234)
    return (np.eye(3) + np.random.rand(*trax[::-1], 3, 3) / 5).T


class Statevars:
    "A Neo-Hookean model which stores the maximum of the first invariant."

    def __init__(self):
        self.ncells = []
        self.threads = set()

    def gradient(self, I1, I2, I3, statevars):
        self.ncells.append(I1.shape[-1])
        self.threads.add(threading.get_ident())
        statevars_new = np.maximum(statevars, I1)
        return InvariantsGradient(dWdI1=0.1 * statevars_new[0], statevars=statevars_new)

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian(d2WdI1dI1=0.1 * (I1 > statevars[0]))


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("finalize", [False, True])
@pytest.mark.parametrize("space", spaces.keys())
@pytest.mark.parametrize("framework", frameworks.keys())
def test_spaces(framework, space, finalize, parallel):
    "The results of the chunks are equal to the evaluation of all cells at once."

    x = [deformation_gradient(8, 25), None]

    umat = spaces[space](frameworks[framework](), finalize=finalize)
    umat.chunksize = None
    P, statevars_new = umat.gradient(x)
    A = umat.hessian(x)[0]

    # 200 points: seven chunks with three or four cells
    chunked = spaces[space](
        frameworks[framework](), finalize=finalize, parallel=parallel
    )
    chunked.chunksize = 32

    assert np.array_equal(chunked.gradient(x)[0], P)
    assert np.array_equal(chunked.hessian(x)[0], A)
    assert chunked.gradient(x)[1] is None


@pytest.mark.parametrize("parallel", [False, True])
def test_statevars(parallel):
    "The state variables are evaluated in the same chunks as the deformation gradient."

    F = deformation_gradient(8, 25)
    statevars = 3 + np.random.rand(1, 8, 25) / 2

    umat = hel.DeformationSpace(hel.InvariantsFramework(Statevars(), nstatevars=1))
    umat.chunksize = None
    P, statevars_new = umat.gradient([F, statevars])
    A = umat.hessian([F, statevars])[0]

    model = Statevars()
    chunked = hel.DeformationSpace(
        hel.InvariantsFramework(model, nstatevars=1), parallel=parallel
    )
    chunked.chunksize = 80

    results = chunked.gradient([F, statevars])
    assert np.array_equal(results[0], P)
    assert np.array_equal(results[1], statevars_new)
    assert np.array_equal(chunked.hessian([F, statevars])[0], A)

    # three chunks, for the gradient and the hessian
    assert sorted(model.ncells) == [8, 8, 8, 8, 9, 9]
    assert (threading.get_ident() in model.threads) is not parallel


def test_trailing_axes():
    "The number of trailing axes is arbitrary."

    umat = spaces["distortional"](frameworks["invariants"]())
    umat.chunksize = 4

    F = deformation_gradient(2, 10)
    P = umat.gradient([F, None])[0]
    A = umat.hessian([F, None])[0]

    # one trailing axis
    assert np.allclose(umat.gradient([F[:, :, 0], None])[0], P[:, :, 0])
    assert np.allclose(umat.hessian([F[:, :, 0], None])[0], A[:, :, :, :, 0])

    # no trailing axes
    assert np.allclose(umat.gradient([F[..., 0, 0], None])[0], P[..., 0, 0])
    assert np.allclose(umat.hessian([F[..., 0, 0], None])[0], A[..., 0, 0])


@pytest.mark.parametrize("ncells", range(1, 30))
@pytest.mark.parametrize("chunksize", [1, 5, 8])
def test_size_of_chunks(ncells, chunksize):
    "All cells are evaluated once and each of several chunks has at least two cells."

    F = deformation_gradient(2, ncells)
    evaluated = []

    def fun(x):
        evaluated.append(x[0].shape[-1])
        return [2 * x[0], x[1], np.ones((3, 3, 1, 1))]

    results = evaluate_chunks(fun, [F, None], chunksize=chunksize)

    assert np.array_equal(results[0], 2 * F)
    assert results[1] is None
    assert results[2].shape == (3, 3, 1, 1)
    assert sum(evaluated) == ncells
    assert len(evaluated) == 1 or min(evaluated) >= 2


def test_parameters_per_cell():
    "Parameters with one value per cell are not split into chunks."

    F = deformation_gradient(8, 25)
    C10 = np.linspace(0.4, 0.6, 25)

    def neo_hooke(C10):
        model = hel.models.invariants.ThirdOrderDeformation(C10=C10)
        umat = hel.DistortionalSpace(hel.InvariantsFramework(model))
        umat.chunksize = 32
        return umat

    P = C10 * neo_hooke(1.0).gradient([F, None])[0]
    A = C10 * neo_hooke(1.0).hessian([F, None])[0]

    assert np.allclose(neo_hooke(C10).gradient([F, None])[0], P)
    assert np.allclose(neo_hooke(C10).hessian([F, None])[0], A)

    model = hel.models.stretches.Ogden(mu=[2 * C10], alpha=[2.0])
    umat = hel.DistortionalSpace(hel.StretchesFramework(model))
    umat.chunksize = 32

    assert np.allclose(umat.gradient([F, None])[0], P)
    assert np.allclose(umat.hessian([F, None])[0], A)


@pytest.mark.parametrize("parallel", [False, True])
def test_exceptions(parallel):
    "Exceptions of the chunks are raised."

    class Invalid:
        def gradient(self, I1, I2, I3, statevars):
            raise ArithmeticError("Invalid model.")

    umat = hel.DeformationSpace(hel.InvariantsFramework(Invalid()), parallel=parallel)
    umat.chunksize = 32

    with pytest.raises(ArithmeticError):
        umat.gradient([deformation_gradient(8, 25), None])


def test_base_class():
    space = hel.spaces._space.Space()

    for method in [space.gradient, space.hessian]:
        with pytest.raises(NotImplementedError):
            method([deformation_gradient(8, 25), None])
