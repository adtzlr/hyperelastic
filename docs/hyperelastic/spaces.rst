Spaces
~~~~~~

:mod:`Spaces <.spaces>` are full or partial deformations on which a given material formulation may be projected to, e.g. to the distortional (part of the deformation) space.

.. image:: images/spaces.png
   :align: center

..  note::
    The stress and elasticity tensors of all spaces are ``nan`` for inverted deformations, i.e. for :math:`\det(\boldsymbol{F}) \le 0`. A Newton-Raphson solver stops as soon as an element is inverted, e.g. to continue with a smaller increment, instead of a possible convergence to a solution with inverted elements.


Combine spaces
--------------

A distortional and a dilatational space are combined by ``&`` to a :class:`decoupled space <.spaces.Decoupled>`. The kinematics and the transformation of the stress and elasticity tensors are only evaluated once, i.e. the dilatational part requires nearly no additional time.

..  code-block:: python

    import hyperelastic

    ogden = hyperelastic.models.stretches.Ogden(mu=[1.0], alpha=[1.7])
    tod = hyperelastic.models.invariants.ThirdOrderDeformation(C10=10.0, C20=1.0)

    distortional = hyperelastic.StretchesFramework(ogden)
    dilatational = hyperelastic.InvariantsFramework(tod)

    umat = hyperelastic.DistortionalSpace(distortional) & hyperelastic.DilatationalSpace(dilatational)

    # is identical to
    umat = hyperelastic.DecoupledSpace(distortional=distortional, dilatational=dilatational)

Instead of a framework, a volumetric model :math:`U(J)` may be used for the dilatational space.

..  code-block:: python

    U = hyperelastic.models.volumetric.Linear(bulk=5000.0)
    umat = hyperelastic.DistortionalSpace(distortional) & hyperelastic.DilatationalSpace(U)

The volumetric models are also compatible with FElupe. For nearly-incompressible solid bodies, use the volumetric model for the solid body and only the distortional space for the material.

..  code-block:: python

    umat = hyperelastic.DistortionalSpace(distortional)
    solid = felupe.SolidBodyNearlyIncompressible(umat, field, volumetric=U)

Any other combination, e.g. ``umat & felupe.Volumetric(bulk=5000)``, is a composite material of FElupe.

..  note::
    The methods of FElupe, e.g. ``plot()``, are only available for the combined space if at least one of the spaces is decorated by ``constitutive_material()`` of FElupe.


Chunks of cells
---------------

For large models, the stress and elasticity tensors are evaluated in chunks of cells. The intermediate arrays of a chunk fit into the CPU caches. This is faster and requires less memory than the evaluation of all cells at once. Optionally, the chunks are evaluated by threads.

..  code-block:: python

    import hyperelastic

    model = hyperelastic.models.invariants.ThirdOrderDeformation(C10=0.5)
    framework = hyperelastic.InvariantsFramework(model)

    # evaluate the chunks by threads (default is False)
    umat = hyperelastic.DistortionalSpace(framework, parallel=True)

    # the approximate number of points (quadrature points times cells) per chunk,
    # None evaluates all cells at once (default is 8192)
    umat.chunksize = 4096

..  note::
    Material parameters may be arrays with one value per cell. Then, all cells are evaluated at once. FElupe evaluates composite materials, e.g. ``umat & felupe.Volumetric(bulk=5000)``, in its own chunks. These must be deactivated for such material parameters by the attribute ``chunksize=None`` of the composite material.

.. automodule:: hyperelastic.spaces
   :members:
   :undoc-members:
   :inherited-members:
   :exclude-members: DeformationKinematics, DistortionalKinematics, DilatationalKinematics, DecoupledKinematics