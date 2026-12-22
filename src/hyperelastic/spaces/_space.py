import numpy as np

from ..math import astensor, asvoigt, cdya_ik, det, eye, inv


class Space:
    r"""A base-class for a space with a piola-transformation method to convert Total-
    Lagrange stress or elasticity tensors to other differential force- and differential
    area-vector configurations.

    Parameters
    ----------
    parallel : bool, optional
        Use a threaded version of ``numpy.einsum`` by ``einsumt`` (default is False).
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
    """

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

        if self.parallel:
            from einsumt import einsumt

            self.einsum = einsumt
        else:
            self.einsum = np.einsum

    def _right_cauchy_green(self, F):
        "The right Cauchy-Green deformation tensor in reduced vector storage."
        return asvoigt(self.einsum("kI...,kJ...->IJ...", F, F))

    def _material_derivatives(self, C, statevars, hessian=False):
        """Evaluate the gradient (and the hessian) of the material w.r.t. the given
        right Cauchy-Green deformation tensor, without evaluating the gradient twice.

        Returns
        -------
        tuple
            The gradient, the new state variables and the hessian (None if
            ``hessian=False``).
        """

        if hasattr(self.material, "_evaluate"):
            return self.material._evaluate(C, statevars, hessian=hessian)

        # fallback for materials which only provide the public methods
        dWdC, statevars_new = self.material.gradient(C, statevars)
        d2WdCdC = self.material.hessian(C, statevars) if hessian else None

        return dWdC, statevars_new, d2WdCdC

    def piola(self, F, S, detF=None, C4=None, invC=None):
        """Convert the Total-Lagrange stress or elasticity tensor to the chosen
        configurations for the differential force and area vectors by applying a
        Piola-transformation.
        """

        if C4 is None:
            stress = S

            # piola transformation
            if self.finalize:
                stress = astensor(stress)

                # force --> deformed configuration
                if self.force is None:
                    # check if destination array stress must be broadcasted
                    new_shape = np.broadcast_shapes(F.shape, stress.shape)

                    if not np.allclose(new_shape, stress.shape):
                        # broadcast stress and make a writable contiguous copy
                        stress = np.broadcast_to(stress, new_shape).copy()

                    stress = self.einsum("iI...,IJ...->iJ...", F, stress, out=stress)

                # area --> deformed configuration
                if self.area is None:
                    if detF is None:
                        C = asvoigt(self.einsum("kI...,kJ...->IJ...", F, F))
                        I3 = det(C)
                        detF = np.sqrt(I3)

                    stress = (
                        self.einsum("jJ...,iJ...->ij...", F, stress, out=stress) / detF
                    )

            return stress

        else:
            elasticity = C4

            # piola transformation
            if self.finalize:
                elasticity = astensor(elasticity, 4)
                I3 = None

                # force --> deformed configuration
                if self.force is None:
                    # check if destination array elasticity must be broadcasted
                    new_shape = np.broadcast_shapes((3, 3, *F.shape), elasticity.shape)

                    if not np.allclose(new_shape, elasticity.shape):
                        # broadcast elasticity and make a writable contiguous copy
                        elasticity = np.broadcast_to(elasticity, new_shape).copy()

                    elasticity = self.einsum(
                        "iI...,kK...,IJKL...->iJkL...", F, F, elasticity, out=elasticity
                    )
                    # initial stress contribution
                    elasticity += cdya_ik(eye(S), S)

                # force --> undeformed configuration
                else:
                    # inverse of right Cauchy-Green deformation tensor
                    if invC is None:
                        C = asvoigt(self.einsum("kI...,kJ...->IJ...", F, F))
                        I3 = det(C)
                        invC = inv(C, determinant=I3)

                    # initial stress contribution
                    elasticity += cdya_ik(invC, S)

                # area --> deformed configuration
                if self.area is None:
                    # determinant of deformation gradient
                    if detF is None:
                        # determinant of right Cauchy-Green deformation tensor
                        if I3 is None:
                            C = asvoigt(self.einsum("kI...,kJ...->IJ...", F, F))
                            I3 = det(C)

                        detF = np.sqrt(I3)

                    elasticity = (
                        self.einsum(
                            "jJ...,lL...,iJkL...->ijkl...",
                            F,
                            F,
                            elasticity,
                            out=elasticity,
                        )
                        / detF
                    )

            return elasticity

    def __and__(self, other_material):
        """Combine this space with another material to a composite material of FElupe,
        e.g. a distortional space with a volumetric material.

        ..  note::
            This requires FElupe.

        Examples
        --------
        >>> import felupe as fem
        >>> import hyperelastic as hel

        >>> model = hel.models.invariants.ThirdOrderDeformation(C10=0.5)
        >>> umat = hel.DistortionalSpace(hel.InvariantsFramework(model))
        >>> umat = umat & fem.Volumetric(bulk=5000)
        """

        from felupe import CompositeMaterial

        return CompositeMaterial(self, other_material)


def _parameters(material):
    """Return the material parameters of the (innermost) model of a material, i.e. the
    ``kwargs`` of the model wrapped by a framework (empty if not available)."""

    while hasattr(material, "material"):
        material = material.material

    return getattr(material, "kwargs", {})
