import felupe as fem
import numpy as np
import pytest
import torch

import hyperelastic


def yeoh(I1, I2, I3, C10, C20, C30):
    "Yeoh isotropic hyperelastic material formulation."
    return C10 * (I1 - 3) + C20 * (I1 - 3) ** 2 + C30 * (I1 - 3) ** 3


@pytest.fixture(autouse=True)
def restore_default_dtype():
    "Restore the default dtype of PyTorch after each test."

    dtype = torch.get_default_dtype()
    yield
    torch.set_default_dtype(dtype)


def test_torch():
    model1 = hyperelastic.models.invariants.TorchModel(
        yeoh, C10=0.5, C20=-0.05, C30=0.02
    )
    framework1 = hyperelastic.InvariantsFramework(model1)
    umat1 = hyperelastic.DistortionalSpace(framework1)

    model2 = hyperelastic.models.invariants.ThirdOrderDeformation(
        C10=0.5, C20=-0.05, C30=0.02
    )
    framework2 = hyperelastic.InvariantsFramework(model2)
    umat2 = hyperelastic.DistortionalSpace(framework2)

    # uniaxial incompressible deformation
    stretch = np.linspace(0.7, 2.5, 181)

    simulation1 = hyperelastic.lab.Simulation(
        loadcase=hyperelastic.lab.Uniaxial(),
        stretch=stretch,
        material=lambda **kwargs: umat1,
        labels=[],
        parameters=[],
    )
    x = simulation1.stress()

    simulation2 = hyperelastic.lab.Simulation(
        loadcase=hyperelastic.lab.Uniaxial(),
        stretch=stretch,
        material=lambda **kwargs: umat2,
        labels=[],
        parameters=[],
    )
    y = simulation2.stress()

    assert np.allclose(x, y)


functions = {
    "neo-hooke": lambda I1, I2, I3: 0.5 * (I1 - 3),
    "mooney-rivlin": lambda I1, I2, I3: 0.5 * (I1 - 3) + 0.1 * (I2 - 3),
    "yeoh": lambda I1, I2, I3: yeoh(I1, I2, I3, C10=0.5, C20=-0.05, C30=0.02),
    "gent": lambda I1, I2, I3: -25 * torch.log(1 - (I1 - 3) / 50),
    "mixed": lambda I1, I2, I3: 0.5 * (I1 - 3) + 0.1 * (I1 - 3) * (I2 - 3),
    "exponential": lambda I1, I2, I3: 0.5 * torch.exp(0.1 * (I1 - 3) * (I2 - 3)),
    "neo-hooke-compressible": lambda I1, I2, I3: (
        0.5 * (I1 - 3 - torch.log(I3)) + (I3 - 1) ** 2
    ),
    "all-invariants": lambda I1, I2, I3: 0.1 * I1 * I2 * I3 + 0.2 * I1**2 * I3,
    "constant": lambda I1, I2, I3: 0.0,
}


def deformation_gradient(dtype=np.float64):
    np.random.seed(5321)
    F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 2, 3) / 5
    return F.astype(dtype)


@pytest.mark.parametrize("default_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("fun", functions.values(), ids=functions.keys())
def test_torch_finite_differences(fun, default_dtype):
    """The stress and elasticity tensors vs. finite differences of the strain energy
    function and the stress, independent of the default dtype of PyTorch."""

    torch.set_default_dtype(default_dtype)

    model = hyperelastic.models.invariants.TorchModel(fun)
    umat = hyperelastic.DeformationSpace(hyperelastic.InvariantsFramework(model))

    def energy(F):
        C = np.einsum("kI...,kJ...->IJ...", F, F)
        I1 = np.einsum("II...->...", C)
        I2 = (I1**2 - np.einsum("IJ...,IJ...->...", C, C)) / 2
        I3 = np.linalg.det(C.T).T
        W = fun(*[torch.tensor(I) for I in (I1, I2, I3)])
        return np.broadcast_to(W, I1.shape)

    def stress(F):
        return np.broadcast_to(umat.gradient([F, None])[0], F.shape)

    def finite_differences(f, F, h=1e-6):
        dfdF = np.zeros((*f(F).shape[:-2], *F.shape))
        for k in range(3):
            for l in range(3):
                dF = np.zeros_like(F)
                dF[k, l] = h
                dfdF[..., k, l, :, :] = (f(F + dF) - f(F - dF)) / (2 * h)
        return dfdF

    F = deformation_gradient()

    assert np.allclose(stress(F), finite_differences(energy, F), atol=1e-7)
    assert np.allclose(
        umat.hessian([F, None])[0], finite_differences(stress, F), atol=1e-7
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_torch_dtype(dtype):
    "The dtype of the invariants is preserved."

    model = hyperelastic.models.invariants.TorchModel(functions["all-invariants"])
    I1, I2, I3 = [np.full((2, 3), value, dtype=dtype) for value in (3.1, 3.2, 1.1)]

    assert model.gradient(I1, I2, I3, None).dWdI1.dtype == dtype
    assert model.hessian(I1, I2, I3, None).d2WdI1dI3.dtype == dtype


def run_felupe(dtype):
    torch.set_default_dtype(dtype)

    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    boundaries = fem.dof.uniaxial(field, clamped=True, return_loadcase=False)

    model = hyperelastic.models.invariants.TorchModel(
        yeoh, C10=0.5, C20=-0.05, C30=0.02
    )
    framework = hyperelastic.InvariantsFramework(model)
    umat = hyperelastic.DistortionalSpace(framework)
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)

    move = fem.math.linsteps([0, 1], num=5)
    step = fem.Step(
        items=[solid], ramp={boundaries["move"]: move}, boundaries=boundaries
    )

    job = fem.CharacteristicCurve(steps=[step], boundary=boundaries["move"])
    job.evaluate(tol=np.sqrt(torch.finfo(dtype).eps))


def test_torch_felupe_single_precision():
    run_felupe(dtype=torch.float32)


def test_torch_felupe_double_precision():
    run_felupe(dtype=torch.float64)


if __name__ == "__main__":
    test_torch()
    test_torch_felupe_single_precision()
    test_torch_felupe_double_precision()
