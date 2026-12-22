from collections.abc import MutableMapping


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


class Parameters(MutableMapping):
    """A common view on the material parameters of several dicts, e.g. of a model and
    its framework.

    The values are not copied. They are read from and written to the dict which contains
    the parameter. The names of the parameters can't be changed.

    Examples
    --------
    >>> from hyperelastic.models._parameters import Parameters

    >>> model, framework = dict(C10=0.5), dict(exponent=1.4)
    >>> parameters = Parameters(model, framework)
    >>> parameters
    {'C10': 0.5, 'exponent': 1.4}

    >>> parameters["exponent"] = 2.0
    >>> framework
    {'exponent': 2.0}
    """

    def __init__(self, *dicts):
        names = [name for kwargs in dicts for name in kwargs]
        duplicates = sorted({name for name in names if names.count(name) > 1})

        if duplicates:
            raise ValueError(
                "The names of the material parameters are not unique: "
                f"{', '.join(duplicates)}."
            )

        self.dicts = dicts

    def _find(self, name):
        for kwargs in self.dicts:
            if name in kwargs:
                return kwargs

        raise KeyError(name)

    def __getitem__(self, name):
        return self._find(name)[name]

    def __setitem__(self, name, value):
        self._find(name)[name] = value

    def __delitem__(self, name):
        raise TypeError("Material parameters can't be deleted.")

    def __iter__(self):
        return (name for kwargs in self.dicts for name in kwargs)

    def __len__(self):
        return sum(len(kwargs) for kwargs in self.dicts)

    def __repr__(self):
        return repr(dict(self))
