Containers
~~~~~~~~~~

The kinematics of the :mod:`Spaces <.spaces>` and :mod:`Frameworks <.frameworks>` as well as the partial derivatives of the :mod:`Models <.models>` are returned as frozen dataclasses with named fields.

.. _containers-derivatives:

Derivatives of the models
-------------------------

These containers are required for the definition of a model.

.. automodule:: hyperelastic.models._derivatives
   :no-members:

.. autoclass:: hyperelastic.models.InvariantsGradient

.. autoclass:: hyperelastic.models.InvariantsHessian

.. autoclass:: hyperelastic.models.StretchesGradient

.. autoclass:: hyperelastic.models.StretchesHessian
   :members: asarray

Kinematics of the spaces
------------------------

The results of ``kinematics()``.

.. autoclass:: hyperelastic.spaces.DeformationKinematics

.. autoclass:: hyperelastic.spaces.DistortionalKinematics

.. autoclass:: hyperelastic.spaces.DilatationalKinematics

.. autoclass:: hyperelastic.spaces.DecoupledKinematics

Kinematics of the frameworks
----------------------------

The results of ``kinematics()``.

.. autoclass:: hyperelastic.frameworks.InvariantsKinematics

.. autoclass:: hyperelastic.frameworks.StretchesKinematics

.. autoclass:: hyperelastic.frameworks.GeneralizedInvariantsKinematics
