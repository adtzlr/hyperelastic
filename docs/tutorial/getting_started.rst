Getting Started
---------------

:mod:`Spaces <.spaces>` are full or partial deformations on which a given material formulation should be projected to, e.g. to the distortional (part of the deformation) space. Generalized *Total-Lagrange* :mod:`Frameworks <.frameworks>` for isotropic hyperelastic material formulations based on the invariants of the right Cauchy-Green deformation tensor and the principal stretches enable a clean coding of isotropic material formulations.

The :mod:`Math <.math>`-module provides helpers in reduced vector `Voigt <https://en.wikipedia.org/wiki/Voigt_notation>`_ storage for symmetric three-dimensional second-order tensors along with a matrix storage for (at least minor) symmetric three-dimensional fourth-order tensors.

Material :mod:`model formulations <.models>` have to be created as classes with methods for the evaluation of the `gradient` (stress) and the `hessian` (elasticity) of the strain energy function. It depends on the :mod:`Framework <.frameworks>` which derivatives have to be defined, e.g. the derivatives w.r.t. the invariants of the right Cauchy-Green deformation tensor or w.r.t. the principal stretches. An instance of a :mod:`Framework <.frameworks>` has to be applied on a :mod:`Space <.spaces>`.

First, let's import hyperelastic.

..  code-block:: python

    import hyperelastic

Available material formulations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| Model Formulation                                                           | Framework                                    | Parameters                                     |
+=============================================================================+==============================================+================================================+
| :class:`Third Order Deformation <.models.invariants.ThirdOrderDeformation>` | :class:`Invariants <.frameworks.Invariants>` | :math:`C_{10}, C_{01}, C_{11}, C_{20}, C_{30}` |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Compressible Neo-Hooke <.models.invariants.NeoHookeCompressible>`   | :class:`Invariants <.frameworks.Invariants>` | :math:`\mu, \lambda`                           |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Torch Autograd Hyperelastic <.models.invariants.TorchModel>`        | :class:`Invariants <.frameworks.Invariants>` | :math:`\psi(I_1, I_2, I_3)`                    |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Ogden <.models.stretches.Ogden>`                                    | :class:`Stretches <.frameworks.Stretches>`   | :math:`\mu, \alpha`                            |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Linear <.models.volumetric.Linear>`                                 | \- (volumetric model)                        | :math:`K`                                      |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Seth-Hill <.models.volumetric.SethHill>`                            | \- (volumetric model)                        | :math:`K, k`                                   |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+
| :class:`Simo-Taylor <.models.volumetric.SimoTaylor>`                        | \- (volumetric model)                        | :math:`K`                                      |
+-----------------------------------------------------------------------------+----------------------------------------------+------------------------------------------------+

An instance of one of these models is then embedded into the corresponding :mod:`Framework <.frameworks>`, which is further applied onto a :mod:`Space <.spaces>`.

..  code-block:: python

    model = hyperelastic.models.invariants.ThirdOrderDeformation(C10=0.5)
    framework = hyperelastic.InvariantsFramework(model)
    umat = hyperelastic.DistortionalSpace(framework)

The distortional space has no resistance against a change of volume. A complete material formulation is either decoupled or coupled. For the decoupled formulation, combine the distortional with the :class:`dilatational space <.spaces.Dilatational>`, which takes a volumetric model or another framework.

..  code-block:: python

    volumetric = hyperelastic.models.volumetric.Linear(bulk=5000)
    umat = umat & hyperelastic.DilatationalSpace(volumetric)

A coupled formulation is applied on the :class:`deformation space <.spaces.Deformation>`.

..  code-block:: python

    model = hyperelastic.models.invariants.NeoHookeCompressible(mu=1.0, lmbda=2.0)
    framework = hyperelastic.InvariantsFramework(model)
    umat = hyperelastic.DeformationSpace(framework)


.. note::
   Instead of using the implemented models, define your own material model formulation with manual, automatic or symbolic differentiation with the help of your favourite package, e.g. `PyTorch <https://pytorch.org/>`_, `JAX <https://jax.readthedocs.io/en/latest/>`_, `Tensorflow <https://www.tensorflow.org/>`_, `TensorTRAX <https://github.com/adtzlr/tensortrax>`_, `SymPy <https://www.sympy.org/en/index.html>`_, etc.

.. note::
   Define the material parameters of your own model as class attributes by :class:`Parameter <.models.Parameter>`. They are stored in the ``kwargs`` of the model, which are required for the fit of the material parameters with FElupe. The partial derivatives are returned as :ref:`containers <containers-derivatives>`.

Invariant-based material formulations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A minimal template for an invariant-based material formulation applied on the distortional space:

..  code-block:: python

    from hyperelastic.models import InvariantsGradient, InvariantsHessian


    class MyInvariantsModel:
        def gradient(self, I1, I2, I3, statevars):
            """The gradient as the partial derivative of the strain energy function w.r.t.
            the invariants of the right Cauchy-Green deformation tensor."""

            # user code, only the non-zero derivatives are provided (by keyword)
            return InvariantsGradient(dWdI1=..., dWdI2=..., dWdI3=...)

        def hessian(self, I1, I2, I3, statevars):
            """The hessian as the second partial derivatives of the strain energy function
            w.r.t. the invariants of the right Cauchy-Green deformation tensor."""

            # user code, only the non-zero derivatives are provided (by keyword)
            return InvariantsHessian(
                d2WdI1dI1=..., d2WdI2dI2=..., d2WdI3dI3=...,
                d2WdI1dI2=..., d2WdI2dI3=..., d2WdI1dI3=...,
            )

    model = MyInvariantsModel()
    framework = hyperelastic.InvariantsFramework(model)
    umat = hyperelastic.DistortionalSpace(framework)

..  note::
    The :class:`distortional space <.spaces.Distortional>` evaluates the model for the distortional part of the deformation, i.e. the third invariant is one and the derivatives w.r.t. the third invariant have no effect.


Principal stretch-based material formulations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
A minimal template for a principal stretch-based material formulation applied on the distortional space:

..  code-block:: python

    from hyperelastic.models import StretchesGradient, StretchesHessian


    class MyStretchesModel:
        def gradient(self, λ, statevars):
            """The gradient as the partial derivative of the strain energy function w.r.t.
            the principal stretches."""

            # user code
            dWdλ1, dWdλ2, dWdλ3 = 0 * λ

            return StretchesGradient(dWdλ=[dWdλ1, dWdλ2, dWdλ3])

        def hessian(self, λ, statevars):
            """The hessian as the second partial derivatives of the strain energy function
            w.r.t. the principal stretches."""

            # user code, only the non-zero derivatives are provided (by keyword)
            return StretchesHessian(
                d2Wdλ1dλ1=..., d2Wdλ2dλ2=..., d2Wdλ3dλ3=...,
                d2Wdλ1dλ2=..., d2Wdλ2dλ3=..., d2Wdλ1dλ3=...,
            )


    model = MyStretchesModel()
    framework = hyperelastic.StretchesFramework(model)
    umat = hyperelastic.DistortionalSpace(framework)

Plot and fit with FElupe
~~~~~~~~~~~~~~~~~~~~~~~~
hyperelastic does not require `FElupe <https://felupe.readthedocs.io>`_, but its tools for constitutive materials may be used to plot the material behaviour and to fit the material parameters on experimental data. They are added to a :mod:`Space <.spaces>` by a decorator.

..  code-block:: python

    import numpy as np
    from felupe.constitution import constitutive_material

    DistortionalSpace = constitutive_material(hyperelastic.DistortionalSpace)

    model = hyperelastic.models.stretches.Ogden(mu=[1.0], alpha=[2.0])
    umat = DistortionalSpace(hyperelastic.StretchesFramework(model))

    # uniaxial and biaxial tension: stretch and force per undeformed area
    ux = np.array([[1.0, 1.2, 1.5, 2.0, 2.5], [0.0, 0.42, 0.79, 1.18, 1.49]])
    bx = np.array([[1.0, 1.1, 1.3, 1.5, 1.7], [0.0, 0.42, 0.88, 1.13, 1.33]])

    # fit all material parameters of the model
    umat_new, result = umat.optimize(ux=ux, bx=bx, incompressible=True)
    print(umat_new.kwargs)

    # plot the force per undeformed area vs. the stretch
    ax = umat_new.plot(incompressible=True)
    ax.plot(*ux, "C0x")
    ax.plot(*bx, "C2x")

..  image:: images/fig_felupe-ogden.png

..  note::
    The exponent of the :class:`generalized-invariants framework <.frameworks.GeneralizedInvariants>` is constant by default. It is only fitted if the framework is created with ``include_kwargs=True``.

..  seealso::
    `ConstitutiveMaterial <https://felupe.readthedocs.io/en/latest/felupe/constitution.html#felupe.ConstitutiveMaterial>`_
        The methods ``plot()``, ``optimize()`` and ``is_stable()`` in the documentation of FElupe.
