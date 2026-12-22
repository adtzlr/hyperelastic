from .._derivatives import InvariantsGradient, InvariantsHessian


class TorchModel:
    r"""Isotropic hyperelastic material formulation based on a given strain energy
    density function ``fun(I1, I2, I3, **kwargs)`` per unit undeformed volume. The
    gradients are carried out by automatic differentiation using PyTorch.

    ..  math::

        \psi = \psi(I_1, I_2, I_3)

    ..  note::
        The strain energy density function is evaluated with the floating-point precision
        of the invariants, i.e. double-precision for a deformation gradient of dtype
        ``float64``. If ``fun`` contains tensors, e.g. the weights of a neural network,
        they must have the same dtype. PyTorch creates tensors in single-precision by
        default, this is changed by

        ..  code-block:: python

            import torch

            torch.set_default_dtype(torch.float64)

    Examples
    --------

    >>> import hyperelastic

    >>> def yeoh(I1, I2, I3, C10, C20, C30):
    ...     "Yeoh isotropic hyperelastic material formulation."
    ...     return C10 * (I1 - 3) + C20 * (I1 - 3) ** 2 + C30 * (I1 - 3) ** 3

    >>> model = hyperelastic.models.invariants.TorchModel(
    ...     yeoh, C10=0.5, C20=-0.05, C30=0.02
    ... )
    >>> framework = hyperelastic.InvariantsFramework(model)
    >>> umat = hyperelastic.DistortionalSpace(framework)
    """

    def __init__(self, fun, **kwargs):
        self.fun = fun
        self.kwargs = kwargs

    def _grad(self, fun, x, create_graph=False):
        """Return the gradient of a sum of a tensor ``fun`` w.r.t. ``x`` or None if
        ``fun`` does not depend on ``x``."""

        import torch

        # not a tensor, e.g. None, or a constant tensor
        if not getattr(fun, "requires_grad", False):
            return None

        # the graph is retained because it is evaluated for all invariants
        return torch.autograd.grad(
            fun.sum(),
            x,
            allow_unused=True,
            retain_graph=True,
            create_graph=create_graph,
        )[0]

    def _first_derivatives(self, I1, I2, I3, create_graph=False):
        """Return the invariants and the first partial derivatives of the strain energy
        function w.r.t. the invariants as tensors."""

        import torch

        # copy the arrays (preserves the dtype)
        invariants = [torch.tensor(I, requires_grad=True) for I in (I1, I2, I3)]
        W = self.fun(*invariants, **self.kwargs)

        return invariants, [self._grad(W, I, create_graph) for I in invariants]

    def gradient(self, I1, I2, I3, statevars):
        """The gradient as the partial derivative of the strain energy function w.r.t.
        the invariants."""

        _, dWdI = self._first_derivatives(I1, I2, I3)
        dWdI1, dWdI2, dWdI3 = [_asarray(dWdIi) for dWdIi in dWdI]

        return InvariantsGradient(
            dWdI1=dWdI1, dWdI2=dWdI2, dWdI3=dWdI3, statevars=statevars
        )

    def hessian(self, I1, I2, I3, statevars):
        """The hessian as the second partial derivatives of the strain energy function
        w.r.t. the invariants."""

        (I1, I2, I3), (dWdI1, dWdI2, dWdI3) = self._first_derivatives(
            I1, I2, I3, create_graph=True
        )

        return InvariantsHessian(
            d2WdI1dI1=_asarray(self._grad(dWdI1, I1)),
            d2WdI2dI2=_asarray(self._grad(dWdI2, I2)),
            d2WdI3dI3=_asarray(self._grad(dWdI3, I3)),
            d2WdI1dI2=_asarray(self._grad(dWdI1, I2)),
            d2WdI2dI3=_asarray(self._grad(dWdI2, I3)),
            d2WdI1dI3=_asarray(self._grad(dWdI1, I3)),
        )


def _asarray(tensor):
    "Convert a tensor to an array (None is returned unchanged)."

    return None if tensor is None else tensor.detach().numpy()
