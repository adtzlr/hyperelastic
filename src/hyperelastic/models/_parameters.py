class Parameter:
    """A material parameter of a model, which is stored in the ``kwargs`` of the model.

    The attribute reads and writes ``model.kwargs[name]``. Hence, the ``kwargs`` are the
    only place where the values of the material parameters are stored and changed values
    are always considered by the model.

    Examples
    --------
    >>> from hyperelastic.models.invariants import ThirdOrderDeformation

    >>> model = ThirdOrderDeformation(C10=0.5)
    >>> model.kwargs["C10"] = 0.3
    >>> model.C10
    0.3

    >>> model.C10 = 0.4
    >>> model.kwargs["C10"]
    0.4
    """

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, model, owner=None):
        if model is None:
            return self

        return model.kwargs[self.name]

    def __set__(self, model, value):
        model.kwargs[self.name] = value
