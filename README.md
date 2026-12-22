<p align="center">
  <a href="https://github.com/adtzlr/hyperelastic"><img src="https://github.com/adtzlr/hyperelastic/assets/5793153/d875ecd0-a23f-4c11-87c4-0aa99297ab6d" height="160px"/></a>
  <p align="center">Constitutive <b>hyperelastic</b> material formulations for <a href="https://github.com/adtzlr/felupe">FElupe</a>.</p>
</p>

[![PyPI version shields.io](https://img.shields.io/pypi/v/hyperelastic.svg)](https://pypi.python.org/pypi/hyperelastic/) [![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0) ![Made with love in Graz (Austria)](https://img.shields.io/badge/Made%20with%20%E2%9D%A4%EF%B8%8F%20in-Graz%20(Austria)-0c674a) [![codecov](https://codecov.io/gh/adtzlr/hyperelastic/branch/main/graph/badge.svg)](https://codecov.io/gh/adtzlr/hyperelastic) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.8106469.svg)](https://doi.org/10.5281/zenodo.8106469) [![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff) [![Documentation Status](https://readthedocs.org/projects/hyperelastic/badge/?version=latest)](https://hyperelastic.readthedocs.io/en/latest/?badge=latest) [![PDF Documentation](https://img.shields.io/badge/PDF%20Documentation-8A2BE2)](https://hyperelastic.readthedocs.io/_/downloads/en/latest/pdf/)

Hyperelastic splits an isotropic hyperelastic material formulation into three exchangeable parts: a **model** (the derivatives of the strain energy function), a **framework** (the invariants or principal stretches) and a **space** (the full, distortional or dilatational part of the deformation).

- Write a new material model with only a few lines of code, the framework and the space provide the stress and elasticity tensors.
- The frameworks and spaces don't use automatic differentiation. A model is free to evaluate its derivatives manually, symbolically or by automatic differentiation. The performance is comparable to [tensortrax](https://github.com/adtzlr/tensortrax).
- [NumPy](https://numpy.org/) is the only dependency. The materials are ready to use in [FElupe](https://felupe.readthedocs.io).

# Installation
Install Python 3.11 or later, fire up 🔥 a terminal and run 🏃

```shell
pip install hyperelastic
```

The examples below also require `pip install felupe[plot]`.

# Usage
Define the non-zero derivatives of the strain energy function, here of the Neo-Hookean model `W = mu / 2 * (I1 - 3)`, and apply the framework on a space.

```python
import numpy as np
import hyperelastic as hel
from hyperelastic.models import InvariantsGradient, InvariantsHessian, Parameter


class NeoHooke:
    mu = Parameter()

    def __init__(self, mu):
        self.mu = mu

    def gradient(self, I1, I2, I3, statevars):
        return InvariantsGradient(dWdI1=self.mu / 2 * np.ones_like(I1))

    def hessian(self, I1, I2, I3, statevars):
        return InvariantsHessian()  # all second derivatives are zero


framework = hel.InvariantsFramework(NeoHooke(mu=1.0))
umat = hel.DistortionalSpace(framework)
```

The distortional space has no resistance against a change of volume. Combine it with a dilatational space for a complete material formulation.

```python
volumetric = hel.models.volumetric.Linear(bulk=5000)
umat_vol = umat & hel.DilatationalSpace(volumetric)
```

For nearly-incompressible solid bodies in FElupe, use the distortional space as material and the volumetric model for the solid body.

```python
import felupe as fem

mesh = fem.Cube(n=6)
region = fem.RegionHexahedron(mesh)
field = fem.FieldContainer([fem.Field(region, dim=3)])
boundaries = fem.dof.uniaxial(field, clamped=True)
solid = fem.SolidBodyNearlyIncompressible(umat, field, volumetric=volumetric)

ramp = {boundaries["move"]: fem.math.linsteps([0, 1], num=5)}
step = fem.Step(items=[solid], ramp=ramp, boundaries=boundaries)
job = fem.Job(steps=[step]).evaluate()
```

Plot the material behaviour and fit the material parameters with the tools of FElupe, see [Getting Started](https://hyperelastic.readthedocs.io/en/latest/tutorial/getting_started.html#plot-and-fit-with-felupe).

```python
from felupe.constitution import constitutive_material

umat = constitutive_material(hel.DistortionalSpace)(framework)
ax = umat.plot(incompressible=True)
```

# Frameworks and Models
| Framework | Arguments of the strain energy function | Available models |
|---|---|---|
| [`InvariantsFramework`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/frameworks.html#hyperelastic.frameworks.Invariants) | invariants of the right Cauchy-Green deformation tensor | [`ThirdOrderDeformation`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.invariants.ThirdOrderDeformation) (incl. Neo-Hooke, Mooney-Rivlin and Yeoh), [`NeoHookeCompressible`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.invariants.NeoHookeCompressible), [`TorchModel`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.invariants.TorchModel) (automatic differentiation by PyTorch) |
| [`StretchesFramework`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/frameworks.html#hyperelastic.frameworks.Stretches) | principal stretches | [`Ogden`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.stretches.Ogden) |
| [`GeneralizedInvariantsFramework`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/frameworks.html#hyperelastic.frameworks.GeneralizedInvariants) | normalized invariants of a strain measure, e.g. of the Seth-Hill family | all invariant-based models |

A function of the volume ratio is used in the dilatational space without a framework. Available volumetric models are [`Linear`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.volumetric.Linear), [`SethHill`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.volumetric.SethHill) and [`SimoTaylor`](https://hyperelastic.readthedocs.io/en/latest/hyperelastic/models.html#hyperelastic.models.volumetric.SimoTaylor).

The invariants of a generalized strain measure are normalized, i.e. the initial shear modulus does not depend on the exponent. This turns each invariant-based model into a family of models with one additional parameter.

```python
model = hel.models.invariants.ThirdOrderDeformation(C10=0.4, C01=0.1)
framework = hel.GeneralizedInvariantsFramework(
    model, fun=hel.models.generalized.deformation, exponent=1.4
)
umat = hel.DistortionalSpace(framework)
```

The theory, the templates for user-defined models and the API are given in the [documentation](https://hyperelastic.readthedocs.io). All notable changes are listed in the [changelog](https://github.com/adtzlr/hyperelastic/blob/main/CHANGELOG.md). If you use this package in a publication, please [cite](https://doi.org/10.5281/zenodo.8106469) it.

# License
Hyperelastic - Constitutive hyperelastic material formulations for FElupe (C) 2023-2026 Andreas Dutzler, Graz (Austria).

This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this program. If not, see <https://www.gnu.org/licenses/>.
