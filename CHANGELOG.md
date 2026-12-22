# Changelog
All notable changes to this project will be documented in this file. The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Add `DecoupledSpace(distortional, dilatational)`, which evaluates a distortional and a dilatational space at once ([#87](https://github.com/adtzlr/hyperelastic/pull/87)).
- Add the volumetric models `Linear`, `SethHill` and `SimoTaylor` in `hyperelastic.models.volumetric`. They are directly used in the dilatational space, e.g. `DilatationalSpace(Linear(bulk=5000))`, and are also compatible with FElupe ([#88](https://github.com/adtzlr/hyperelastic/pull/88)).
- Add the compressible model `NeoHookeCompressible` for the deformation space ([#89](https://github.com/adtzlr/hyperelastic/pull/89)).

### Changed
- Return `nan` for the stress and elasticity tensors of inverted deformations, i.e. `det(F) <= 0`. Previously, finite values were returned and a solution with inverted elements was possible ([#92](https://github.com/adtzlr/hyperelastic/pull/92)).
- Return a `DecoupledSpace` for `DistortionalSpace(...) & DilatationalSpace(...)` instead of a composite material of FElupe. FElupe is not required for this combination. The methods of FElupe, e.g. `plot()`, are only available if one of the spaces is decorated by `constitutive_material()`. Material parameters with equal names get a prefix, e.g. `distortional_C10` and `dilatational_C10` ([#87](https://github.com/adtzlr/hyperelastic/pull/87)).
- Improve the performance of the dilatational space by a scalar evaluation of the frameworks ([#87](https://github.com/adtzlr/hyperelastic/pull/87)).

## [0.12.0] - 2026-12-22

### Added
- Add `kinematics()` to the spaces and frameworks. The results are returned as frozen dataclasses, e.g. `DistortionalKinematics` or `InvariantsKinematics` ([#42](https://github.com/adtzlr/hyperelastic/pull/42)).
- Add containers for the derivatives of the material models: `InvariantsGradient`, `InvariantsHessian`, `StretchesGradient` and `StretchesHessian` in `hyperelastic.models`. Only the non-zero derivatives have to be provided ([#43](https://github.com/adtzlr/hyperelastic/pull/43)).
- Add support for the composite materials of FElupe, e.g. `umat & fem.Volumetric(bulk=5000)`. The spaces have a `kwargs` attribute with the material parameters ([#44](https://github.com/adtzlr/hyperelastic/pull/44)).
- Add support for the parameter optimization of FElupe. Changed `kwargs` are now considered by the models ([#65](https://github.com/adtzlr/hyperelastic/pull/65)).
- Add `models.Parameter` to define the material parameters of a model. The values are stored in the `kwargs` of the model ([#65](https://github.com/adtzlr/hyperelastic/pull/65), [#81](https://github.com/adtzlr/hyperelastic/pull/81)).
- Add support for arrays as parameters of `ThirdOrderDeformation`, e.g. one value per cell ([#65](https://github.com/adtzlr/hyperelastic/pull/65)).
- Add the attribute `chunksize` to the spaces: the stress and elasticity tensors are evaluated in chunks of cells ([#67](https://github.com/adtzlr/hyperelastic/pull/67)).
- Add the argument `GeneralizedInvariants(..., include_kwargs=False)` to include the exponent of the strain-stretch relation in the material parameters ([#71](https://github.com/adtzlr/hyperelastic/pull/71)).
- Add support for the logarithmic limit `exponent=0` of the generalized-invariants framework ([#75](https://github.com/adtzlr/hyperelastic/pull/75)).
- Add the argument `math.eigh(..., bases=True)`. The eigenvectors are returned if it is False ([#70](https://github.com/adtzlr/hyperelastic/pull/70)).
- Add a page with references to the documentation ([#74](https://github.com/adtzlr/hyperelastic/pull/74)).

### Changed
- Evaluate the spaces and frameworks without storing results as attributes ([#42](https://github.com/adtzlr/hyperelastic/pull/42)).
- Return the stress and elasticity tensors in the dtype of the deformation gradient. Previously, the results were always in double precision ([#73](https://github.com/adtzlr/hyperelastic/pull/73)).
- Evaluate the chunks of cells by threads for `parallel=True` of the spaces. `einsumt` is no longer used ([#67](https://github.com/adtzlr/hyperelastic/pull/67)).
- Improve the performance of the elasticity tensors by simplified projections and transformations ([#68](https://github.com/adtzlr/hyperelastic/pull/68), [#69](https://github.com/adtzlr/hyperelastic/pull/69)) and by the evaluation of the tangent of the stretch-based framework in principal axes ([#70](https://github.com/adtzlr/hyperelastic/pull/70)).
- Preserve the dtype of the invariants in `TorchModel`. Tensors inside of the strain energy function, e.g. the weights of a neural network, must have the same dtype as the deformation gradient ([#66](https://github.com/adtzlr/hyperelastic/pull/66)).
- Raise a `ValueError` for inconsistent models, i.e. for a second derivative without the related first derivative ([#43](https://github.com/adtzlr/hyperelastic/pull/43)).

### Deprecated
- Deprecate tuples as return values of the material models. Use the containers for the derivatives instead ([#43](https://github.com/adtzlr/hyperelastic/pull/43)).

### Fixed
- Fix the derivatives of `TorchModel` for most of the strain energy functions, e.g. Neo-Hooke ([#66](https://github.com/adtzlr/hyperelastic/pull/66)).
- Fix `DeformationSpace(..., force=0)` for models with constant stress and elasticity tensors, e.g. Neo-Hooke ([#69](https://github.com/adtzlr/hyperelastic/pull/69)).
- Fix the equations in the docstrings of the spaces, `Ogden` and the generalized-invariants framework ([#74](https://github.com/adtzlr/hyperelastic/pull/74)).

### Removed
- Remove `hyperelastic.lab`. Use the view- and optimization-tools of FElupe instead ([#71](https://github.com/adtzlr/hyperelastic/pull/71)).
- Remove the dependencies `scipy` and `matplotlib`. NumPy is the only remaining dependency ([#71](https://github.com/adtzlr/hyperelastic/pull/71)).
- Remove `models.stretches.GeneralizedInvariantsModel`. It is now a part of the generalized-invariants framework ([#41](https://github.com/adtzlr/hyperelastic/pull/41), [#42](https://github.com/adtzlr/hyperelastic/pull/42)).
- Remove the unused argument `parallel` of the frameworks ([#67](https://github.com/adtzlr/hyperelastic/pull/67)).
- Remove the internal arguments `tensor`, `numpy`, `create_graph` and `retain_graph` of `TorchModel.gradient()` and `TorchModel.hessian()` ([#66](https://github.com/adtzlr/hyperelastic/pull/66)).
- Remove the attributes `c1`, `c2`, `I10`, `I20` and `I30` of the generalized invariants. The coefficients of normalization are evaluated for the current exponent ([#71](https://github.com/adtzlr/hyperelastic/pull/71)).
- Remove the duplicated API pages (`/api/...`) of the documentation ([#77](https://github.com/adtzlr/hyperelastic/pull/77)).

## [0.11.1] - 2026-12-21

### Changed
- Publish the package on PyPI by trusted publishing and use ruff for the code style ([#35](https://github.com/adtzlr/hyperelastic/pull/35)).

### Fixed
- Fix the examples in the docstrings and run them as tests ([#36](https://github.com/adtzlr/hyperelastic/pull/36)).

## [0.11.0] - 2026-12-21

### Changed
- Require Python 3.11 or later ([#30](https://github.com/adtzlr/hyperelastic/pull/30)).

### Fixed
- Fix the contribution of the third invariant in the elasticity tensor of the invariant-based framework ([#30](https://github.com/adtzlr/hyperelastic/pull/30)).
- Fix the stress and elasticity tensors of the dilatational space ([#33](https://github.com/adtzlr/hyperelastic/pull/33)).
- Fix the contribution of the third invariant in the elasticity tensor of the generalized-invariants framework ([#33](https://github.com/adtzlr/hyperelastic/pull/33)).
- Fix the elasticity tensor of the distortional space for material parameters of small magnitude ([#33](https://github.com/adtzlr/hyperelastic/pull/33)).

## Previous versions
See the [releases](https://github.com/adtzlr/hyperelastic/releases) on GitHub.

[Unreleased]: https://github.com/adtzlr/hyperelastic/compare/v0.12.0...HEAD
[0.12.0]: https://github.com/adtzlr/hyperelastic/compare/v0.11.1...v0.12.0
[0.11.1]: https://github.com/adtzlr/hyperelastic/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/adtzlr/hyperelastic/compare/v0.10.2...v0.11.0
