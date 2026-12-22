Spaces
~~~~~~

:mod:`Spaces <.spaces>` are full or partial deformations on which a given material formulation may be projected to, e.g. to the distortional (part of the deformation) space.

.. image:: images/spaces.png
   :align: center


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