import numpy as np

from .._chunks import evaluate_chunks
from ..math import astensor, asvoigt, cdya_ik, inv
from ..models._parameters import Parameters


class Space:
    r"""A base-class for a space with a piola-transformation method to convert Total-
    Lagrange stress or elasticity tensors to other differential force- and differential
    area-vector configurations.

    Parameters
    ----------
    parallel : bool, optional
        Evaluate the chunks of cells by threads (default is False). This requires more
        than one chunk, i.e. there is no effect for small models. The gradient and the
        hessian of the material model must be thread-safe.
    finalize : bool, optional
        Finalize the stress or elasticity tensor (default is True). If true, the stress
        or elasticity tensor are converted to full tensor storage and are transformed
        into given configurations of the differential force and differential area
        vectors. If False, no transformation is performed and no initial stress
        contribution is added to the fourth-order elasticity tensor.
    force : int or None, optional
        The configuration of the differential force vector. 0 invokes the undeformed
        configuration, None the deformed configuration (default is None).
    area : int or None, optional
        The configuration of the differential area vector. 0 invokes the undeformed
        configuration, None the deformed configuration (default is None).

    Attributes
    ----------
    chunksize : int or None
        The approximate number of points, i.e. quadrature points times cells, which are
        evaluated at once (default is 8192). The intermediate arrays of such a chunk of
        cells fit into the CPU caches. This is faster and requires less memory for large
        models. If None, all cells are evaluated at once.

    Notes
    -----
    The last axis of the deformation gradient refers to the cells. The results of a cell
    must not depend on other cells.

    ..  note::
        The stress and elasticity tensors are ``nan`` for inverted deformations, i.e. for
        :math:`\det(\boldsymbol{F}) \le 0`. This stops a Newton-Raphson solver as soon as an
        element is inverted. Otherwise, the solver may converge to a solution with
        inverted elements, because the right Cauchy-Green deformation tensor does not
        contain the sign of the determinant.

    ..  note::
        All cells are evaluated at once if a material parameter in the ``kwargs`` of the
        model is an array with one value per cell. Set ``chunksize=None`` if a model
        contains other arrays with values per cell.

    Examples
    --------
    >>> import numpy as np
    >>> import hyperelastic as hel

    >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
    >>> umat = hel.DistortionalSpace(hel.InvariantsFramework(model), parallel=True)
    >>> umat.chunksize = 4096

    >>> F = np.eye(3).reshape(3, 3, 1, 1) + np.random.rand(3, 3, 8, 2000) / 10
    >>> P, statevars_new = umat.gradient([F, None])
    >>> P.shape
    (3, 3, 8, 2000)
    """

    chunksize = 8192

    def __init__(self, parallel=False, finalize=True, force=None, area=0):
        self.parallel = parallel
        self.finalize = finalize

        # configurations for the
        # * the differential force vector and
        # * differential area vector (line/area/volume)
        self.force = force
        self.area = area

        # the material parameters of the underlying model (e.g. for the composite
        # materials of FElupe)
        self.kwargs = _parameters(getattr(self, "material", None))

    def gradient(self, x):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the deformation gradient.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        list of ndarray
            The list with the first Piola-Kirchhoff stress tensor (or another stress
            tensor, depending on ``finalize``, ``force`` and ``area``) and the updated
            state variables.
        """

        return self._evaluate_chunks(self._gradient, x)

    def hessian(self, x):
        """The hessian as the second partial derivative of the strain energy function
        w.r.t. the deformation gradient.

        Parameters
        ----------
        x : list of ndarray
            The list with the deformation gradient and the state variables.

        Returns
        -------
        list of ndarray
            The list with the fourth-order elasticity tensor, which is associated to the
            stress tensor of the gradient.
        """

        return self._evaluate_chunks(self._hessian, x)

    def _gradient(self, x):
        "Evaluate the gradient of a chunk of cells."
        raise NotImplementedError("A space must implement `_gradient(x)`.")

    def _hessian(self, x):
        "Evaluate the hessian of a chunk of cells."
        raise NotImplementedError("A space must implement `_hessian(x)`.")

    def _evaluate_chunks(self, fun, x):
        "Evaluate a function in chunks of cells."

        chunksize = self.chunksize

        # material parameters with one value per cell can't be split into chunks
        ncells = x[0].shape[-1]
        if _has_cells(list(self.kwargs.values()), ncells):
            chunksize = None

        # Inverted deformations can't be detected by the right Cauchy-Green deformation
        # tensor. The first axis is required for the evaluation in chunks.
        def evaluate(x):
            return [*fun(x), _determinant(x[0])[None]]

        *results, J = evaluate_chunks(
            evaluate, x, chunksize=chunksize, parallel=self.parallel
        )
        valid = J[0] > 0

        if not np.all(valid):
            results[0] = np.where(valid, results[0], np.nan).astype(results[0].dtype)

        return results

    def _right_cauchy_green(self, F):
        "The right Cauchy-Green deformation tensor in reduced vector storage."
        return asvoigt(np.einsum("kI...,kJ...->IJ...", F, F))

    def piola(self, F, S, detF=None, C4=None, invC=None):
        r"""Convert the Total-Lagrange stress or elasticity tensor to the chosen
        configurations for the differential force and area vectors by applying a
        Piola-transformation.

        Parameters
        ----------
        F : ndarray
            The deformation gradient.
        S : ndarray
            The second Piola-Kirchhoff stress tensor (reduced vector storage).
        detF : ndarray or None, optional
            The determinant of the deformation gradient. If None, it is evaluated if
            necessary (default is None).
        C4 : ndarray or None, optional
            The Total-Lagrangian elasticity tensor (reduced matrix storage). If None,
            the stress tensor is transformed (default is None).
        invC : ndarray or None, optional
            The inverse of the right Cauchy-Green deformation tensor (reduced vector
            storage). If None, it is evaluated if necessary (default is None).

        Returns
        -------
        ndarray
            The transformed stress or elasticity tensor. If ``finalize`` is False, the
            given stress or elasticity tensor is returned.

        Notes
        -----
        The elasticity tensor is transformed for the differential force vector in the
        deformed

        ..  math::

            \mathbb{A}_{iJkL} = F_{iI} F_{kK} \mathbb{C}_{IJKL} + \delta_{ik} S_{JL}

        or in the undeformed configuration,

        ..  math::

            \mathbb{A}_{IJKL} = \mathbb{C}_{IJKL} + C^{-1}_{IK} S_{JL}

        where the last terms are the initial stress contributions. Each of the two
        deformation gradients is applied in a separate step.
        """

        if not self.finalize:
            return S if C4 is None else C4

        if self.area is None and detF is None:
            detF = _determinant(F)

        if C4 is None:
            stress = astensor(S)

            # force --> deformed configuration
            if self.force is None:
                stress = np.einsum("iI...,IJ...->iJ...", F, stress)

            # area --> deformed configuration
            if self.area is None:
                stress = np.einsum("jJ...,iJ...->ij...", F, stress) / detF

            return stress

        elasticity = astensor(C4, 4)

        # force --> deformed configuration
        if self.force is None:
            elasticity = np.einsum("kK...,IJKL...->IJkL...", F, elasticity)
            elasticity = np.einsum("iI...,IJkL...->iJkL...", F, elasticity)

            # initial stress contribution (only the components i = k are not zero)
            stress = astensor(S)
            for i in range(3):
                elasticity[i, :, i] += stress

        # force --> undeformed configuration
        else:
            if invC is None:
                invC = inv(self._right_cauchy_green(F))

            # initial stress contribution
            elasticity = elasticity + cdya_ik(invC, S)

        # area --> deformed configuration
        if self.area is None:
            elasticity = np.einsum("lL...,iJkL...->iJkl...", F, elasticity)
            elasticity = np.einsum("jJ...,iJkl...->ijkl...", F, elasticity) / detF

        return elasticity

    def __and__(self, other_material):
        """Combine this space with another material.

        A distortional and a dilatational space are combined to a
        :class:`decoupled space <.spaces.Decoupled>`, which evaluates the kinematics only
        once. Any other combination, e.g. of a distortional space with a volumetric
        material of FElupe, is a composite material of FElupe.

        ..  note::
            FElupe is only required for a composite material.

        Examples
        --------
        >>> import felupe as fem
        >>> import hyperelastic as hel

        >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
        >>> umat = hel.DistortionalSpace(hel.InvariantsFramework(model))
        >>> umat = umat & fem.Volumetric(bulk=5000)
        """

        from ._decoupled import decouple

        decoupled = decouple(self, other_material)
        if decoupled is not None:
            return decoupled

        from felupe import CompositeMaterial

        return CompositeMaterial(self, other_material)


def _determinant(F):
    "The determinant of the deformation gradient, i.e. the volume ratio with its sign."
    return (
        F[0, 0] * (F[1, 1] * F[2, 2] - F[1, 2] * F[2, 1])
        - F[0, 1] * (F[1, 0] * F[2, 2] - F[1, 2] * F[2, 0])
        + F[0, 2] * (F[1, 0] * F[2, 1] - F[1, 1] * F[2, 0])
    )


def _initial(material):
    """The initial variables of a material formulation. A volumetric model ``U(J)``
    doesn't have state variables."""
    return getattr(material, "x", [np.eye(3), np.zeros(0)])


def _material_derivatives(material, C, statevars, hessian=False):
    """Evaluate the gradient (and the hessian) of a material w.r.t. the given right
    Cauchy-Green deformation tensor, without evaluating the gradient twice.

    Returns
    -------
    tuple
        The gradient, the new state variables and the hessian (None if
        ``hessian=False``).
    """

    if hasattr(material, "_evaluate"):
        dWdC, statevars_new, d2WdCdC = material._evaluate(C, statevars, hessian=hessian)

    else:
        # fallback for materials which only provide the public methods
        dWdC, statevars_new = material.gradient(C, statevars)
        d2WdCdC = material.hessian(C, statevars) if hessian else None

    # preserve the dtype, e.g. for material parameters in double-precision
    dWdC = dWdC.astype(C.dtype, copy=False)

    if hessian:
        d2WdCdC = d2WdCdC.astype(C.dtype, copy=False)

    return dWdC, statevars_new, d2WdCdC


def _parameters(material):
    """Return the material parameters of the (innermost) model of a material, i.e. the
    ``kwargs`` of the model wrapped by a framework (empty if not available). The
    ``kwargs`` of a framework are added if its attribute ``include_kwargs`` is True."""

    included = []

    while hasattr(material, "material"):
        if getattr(material, "include_kwargs", False):
            included.append(material.kwargs)

        material = material.material

    kwargs = getattr(material, "kwargs", {})

    return Parameters(kwargs, *included) if included else kwargs


def _has_cells(value, ncells):
    """Check if the last axis of an array (or of any array of a nested list) has the
    length of the cells."""

    if isinstance(value, (list, tuple)):
        return any(_has_cells(item, ncells) for item in value)

    return tuple(getattr(value, "shape", ()))[-1:] == (ncells,)
