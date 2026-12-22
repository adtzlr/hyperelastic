from dataclasses import dataclass

import numpy as np

from ..math import det, inv
from ..models._parameters import Parameters
from ._dilatational import Dilatational, dilatational_derivatives
from ._distortional import Distortional, distortional_elasticity, distortional_stress
from ._space import Space, _initial, _material_derivatives, _parameters


class Decoupled(Space):
    r"""The decoupled space combines the
    :class:`distortional space <.spaces.Distortional>` (isochoric part) and the
    :class:`dilatational space <.spaces.Dilatational>` (volumetric part) of the
    multiplicative split of the deformation gradient [Flory1961]_. The kinematics are
    only evaluated once.

    ..  math::

        \psi = \hat{\psi}(\hat{\boldsymbol{C}}) + U(J)

    In the dilatational space, each material formulation is a scalar function of the
    volume ratio :math:`J`. Its contributions to the second Piola-Kirchhoff stress tensor
    and to the elasticity tensor

    ..  math::

        \boldsymbol{S} &= \hat{\boldsymbol{S}} + J U' \boldsymbol{C}^{-1}

        \mathbb{C} &= \hat{\mathbb{C}} + \left( J U' + J^2 U'' \right)
            \boldsymbol{C}^{-1} \otimes \boldsymbol{C}^{-1}
            - 2 J U' ~\boldsymbol{C}^{-1} \odot \boldsymbol{C}^{-1}

    only consist of tensors which are also part of the distortional space. Hence, they
    are considered by the scalar factors of these tensors. The transformation of the
    stress and elasticity tensors is also evaluated only once.

    Parameters
    ----------
    distortional : object
        The framework (with a model) for the distortional space.
    dilatational : object
        The framework (with a model) or a volumetric model :math:`U(J)`, e.g.
        :class:`Linear <.models.volumetric.Linear>`, for the dilatational space.
    parallel, finalize, force, area
        See the base-class of the spaces.

    Notes
    -----
    ..  warning::
        Do not use a decoupled space in ``SolidBodyNearlyIncompressible`` of FElupe, which
        adds its own volumetric part. Take the distortional space for the solid body and
        pass the volumetric model by its argument ``volumetric`` instead.

    A decoupled space is created by the combination of both spaces with ``&``, in any
    order.

    The state variables of the distortional part are followed by the state variables of
    the dilatational part.

    The ``kwargs`` contain the material parameters of both parts. Parameters with equal
    names in both parts are distinguished by the prefixes ``distortional_`` and
    ``dilatational_``.

    Examples
    --------
    >>> import hyperelastic as hel

    >>> model = hel.models.stretches.Ogden(mu=[1.0], alpha=[1.7])
    >>> distortional = hel.StretchesFramework(model)

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=10.0, C20=1.0)
    >>> dilatational = hel.InvariantsFramework(model)

    >>> umat = hel.DistortionalSpace(distortional) & hel.DilatationalSpace(dilatational)
    >>> type(umat).__name__
    'Decoupled'

    This is identical to

    >>> umat = hel.DecoupledSpace(distortional=distortional, dilatational=dilatational)
    >>> umat.kwargs
    {'mu': [1.0], 'alpha': [1.7], 'C10': 10.0, 'C01': 0, 'C11': 0, 'C20': 1.0, 'C30': 0}
    """

    def __init__(
        self,
        distortional,
        dilatational,
        parallel=False,
        finalize=True,
        force=None,
        area=0,
    ):
        self.distortional = distortional
        self.dilatational = dilatational

        # initial variables for calling
        # ``self.gradient(self.x)`` and ``self.hessian(self.x)``
        statevars = [
            np.asarray(x[-1]) for x in (distortional.x, _initial(dilatational))
        ]
        self._statevars_shapes = [s.shape for s in statevars]
        self.x = [distortional.x[0], np.concatenate([s.ravel() for s in statevars])]

        super().__init__(parallel=parallel, finalize=finalize, force=force, area=area)

        self.kwargs = Parameters(
            _parameters(distortional),
            _parameters(dilatational),
            prefixes=["distortional_", "dilatational_"],
        )

    def kinematics(self, x):
        """The kinematics of the decoupled space.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        :class:`DecoupledKinematics <.spaces.DecoupledKinematics>`
            The deformation gradient, the right Cauchy-Green deformation tensor, its
            third invariant, its inverse and its distortional part.
        """

        F = x[0]
        C = self._right_cauchy_green(F)
        I3 = det(C)

        return DecoupledKinematics(
            F=F, C=C, I3=I3, invC=inv(C, determinant=I3), Cu=I3 ** (-1 / 3) * C
        )

    def _split_statevars(self, statevars):
        "Return the state variables of the distortional and the dilatational part."

        sizes = [int(np.prod(shape)) for shape in self._statevars_shapes]

        if statevars is None or sum(sizes) == 0:
            return statevars, statevars

        if len(statevars) != sum(sizes):
            raise ValueError(
                f"The state variables must have {sum(sizes)} items along the first axis "
                f"({sizes[0]} of the distortional and {sizes[1]} of the dilatational "
                f"part), got {len(statevars)}."
            )

        return [
            values.reshape(*shape, *statevars.shape[1:])
            for values, shape in zip(
                [statevars[: sizes[0]], statevars[sizes[0] :]], self._statevars_shapes
            )
        ]

    def _join_statevars(self, statevars, distortional, dilatational):
        "Return the concatenated state variables of both parts."

        if statevars is None or len(self.x[-1]) == 0:
            return distortional

        return np.concatenate(
            [
                np.reshape(values, (-1, *statevars.shape[1:]))
                for values, shape in zip(
                    [distortional, dilatational], self._statevars_shapes
                )
                if np.prod(shape) > 0
            ]
        )

    def _gradient(self, x):
        k = self.kinematics(x)
        z1, z2 = self._split_statevars(x[-1])

        dWudCu, z1_new, _ = _material_derivatives(self.distortional, k.Cu, z1)
        JdU, z2_new, _ = dilatational_derivatives(self.dilatational, k, z2)

        S = distortional_stress(k, dWudCu, JdU=JdU)
        statevars_new = self._join_statevars(x[-1], z1_new, z2_new)

        return [self.piola(F=k.F, S=S), statevars_new]

    def _hessian(self, x):
        k = self.kinematics(x)
        z1, z2 = self._split_statevars(x[-1])

        dWudCu, _, d2WudCudCu = _material_derivatives(
            self.distortional, k.Cu, z1, hessian=True
        )
        JdU, _, J2d2U = dilatational_derivatives(self.dilatational, k, z2, hessian=True)

        S = distortional_stress(k, dWudCu, JdU=JdU)
        C4 = distortional_elasticity(k, dWudCu, d2WudCudCu, JdU=JdU, J2d2U=J2d2U)

        return [self.piola(F=k.F, S=S, C4=C4, invC=k.invC)]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class DecoupledKinematics:
    """The kinematics of the decoupled space.

    Attributes
    ----------
    F : ndarray
        The deformation gradient.
    C : ndarray
        The right Cauchy-Green deformation tensor (reduced vector storage).
    I3 : ndarray
        The third invariant (the determinant) of the right Cauchy-Green deformation
        tensor.
    invC : ndarray
        The inverse of the right Cauchy-Green deformation tensor.
    Cu : ndarray
        The distortional (unimodular) part of the right Cauchy-Green deformation tensor.
    """

    F: np.ndarray
    C: np.ndarray
    I3: np.ndarray
    invC: np.ndarray
    Cu: np.ndarray


def decouple(first, second):
    """Combine a distortional and a dilatational space, in any order, to a decoupled
    space. None is returned if this is not possible."""

    for distortional, dilatational in [(first, second), (second, first)]:
        if (
            _is_space(distortional, Distortional)
            and _is_space(dilatational, Dilatational)
            and all(
                getattr(distortional, name) == getattr(dilatational, name)
                for name in ["finalize", "force", "area"]
            )
        ):
            break
    else:
        return None

    cls = Decoupled

    # keep the methods of FElupe, e.g. ``plot()``, if a space is decorated
    if any(_is_decorated(space) for space in [first, second]):
        from felupe.constitution import constitutive_material

        cls = constitutive_material(Decoupled)

    umat = cls(
        distortional=distortional.material,
        dilatational=dilatational.material,
        parallel=distortional.parallel or dilatational.parallel,
        finalize=distortional.finalize,
        force=distortional.force,
        area=distortional.area,
    )

    chunksizes = [distortional.chunksize, dilatational.chunksize]
    umat.chunksize = None if None in chunksizes else min(chunksizes)

    return umat


def _is_space(material, Base):
    """Check if a material is an instance of the given space with an unchanged
    evaluation, i.e. False is returned for derived classes with overridden methods."""

    return isinstance(material, Base) and all(
        getattr(type(material), name) is getattr(Base, name)
        for name in ["gradient", "hessian", "_gradient", "_hessian"]
        + ["kinematics", "piola", "_right_cauchy_green"]
    )


def _is_decorated(space):
    "Check if a space is decorated by ``constitutive_material()`` of FElupe."
    return any(cls.__name__ == "ConstitutiveMaterial" for cls in type(space).__mro__)
