import felupe as fem
import sympy as sym

import hyperelastic as hel


def fea(umat):
    mesh = fem.Cube(n=3)
    region = fem.RegionHexahedron(mesh)
    field = fem.FieldContainer([fem.Field(region, dim=3)])
    boundaries = fem.dof.uniaxial(field, clamped=True, return_loadcase=False)
    solid = fem.SolidBodyNearlyIncompressible(umat, field, bulk=5000)
    move = fem.math.linsteps([0, 2], num=3)
    step = fem.Step(
        items=[solid], ramp={boundaries["move"]: move}, boundaries=boundaries
    )
    job = fem.Job(steps=[step])

    return job


def ogden(stretches, mu, alpha):
    x, y, z = stretches
    return 2 * mu / alpha**2 * (x**alpha + y**alpha + z**alpha - 3)


class SymbolicMaterialFormulation:
    def __init__(self, strain_energy_function, **kwargs):
        self.x, self.y, self.z = sym.symbols("λ_1 λ_2 λ_3")
        self.W = strain_energy_function([self.x, self.y, self.z], **kwargs)

        self.dWdx = sym.lambdify([self.x, self.y, self.z], self.W.diff(self.x))
        self.dWdy = sym.lambdify([self.x, self.y, self.z], self.W.diff(self.y))
        self.dWdz = sym.lambdify([self.x, self.y, self.z], self.W.diff(self.z))

        self.d2Wdxdx = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.x, self.x)
        )
        self.d2Wdydy = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.y, self.y)
        )
        self.d2Wdzdz = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.z, self.z)
        )

        self.d2Wdxdy = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.x, self.y)
        )
        self.d2Wdydz = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.y, self.z)
        )
        self.d2Wdxdz = sym.lambdify(
            [self.x, self.y, self.z], self.W.diff(self.x, self.z)
        )

    def gradient(self, stretches, statevars):
        dWdλ = [self.dWdx(*stretches), self.dWdy(*stretches), self.dWdz(*stretches)]
        return hel.models.StretchesGradient(dWdλ=dWdλ)

    def hessian(self, stretches, statevars):
        return hel.models.StretchesHessian(
            d2Wdλ1dλ1=self.d2Wdxdx(*stretches),
            d2Wdλ2dλ2=self.d2Wdydy(*stretches),
            d2Wdλ3dλ3=self.d2Wdzdz(*stretches),
            d2Wdλ1dλ2=self.d2Wdxdy(*stretches),
            d2Wdλ2dλ3=self.d2Wdydz(*stretches),
            d2Wdλ1dλ3=self.d2Wdxdz(*stretches),
        )


def test_distortional_stretches_sympy():
    model = SymbolicMaterialFormulation(ogden, mu=1, alpha=0.436)
    umat = hel.DistortionalSpace(hel.StretchesFramework(model))
    fea(umat).evaluate(verbose=2)


if __name__ == "__main__":
    test_distortional_stretches_sympy()
