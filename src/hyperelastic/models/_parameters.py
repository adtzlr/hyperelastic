from collections.abc import MutableMapping


class Parameter:
    """A material parameter of a model, which is stored in the ``kwargs`` of the model.

    The attribute reads and writes ``model.kwargs[name]``. Hence, the ``kwargs`` are the
    only place where the values of the material parameters are stored and changed values
    are always considered by the model, e.g. by ``optimize()`` of FElupe. The ``kwargs``
    are created with the first value, if the model does not have them.

    Examples
    --------
    >>> import numpy as np
    >>> from hyperelastic.models import InvariantsGradient, InvariantsHessian, Parameter

    >>> class NeoHooke:
    ...     mu = Parameter()
    ...
    ...     def __init__(self, mu):
    ...         self.mu = mu
    ...
    ...     def gradient(self, I1, I2, I3, statevars):
    ...         return InvariantsGradient(dWdI1=self.mu / 2 * np.ones_like(I1))
    ...
    ...     def hessian(self, I1, I2, I3, statevars):
    ...         return InvariantsHessian()

    >>> model = NeoHooke(mu=1.0)
    >>> model.kwargs
    {'mu': 1.0}

    >>> model.kwargs["mu"] = 0.5
    >>> model.mu
    0.5
    """

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, model, owner=None):
        if model is None:
            return self

        return model.kwargs[self.name]

    def __set__(self, model, value):
        if not hasattr(model, "kwargs"):
            model.kwargs = {}

        model.kwargs[self.name] = value


class Parameters(MutableMapping):
    """A common view on the material parameters of several dicts, e.g. of a model and
    its framework.

    The values are not copied. They are read from and written to the dict which contains
    the parameter. The names of the parameters can't be changed.

    Parameters
    ----------
    *dicts : dict
        The dicts with the material parameters.
    prefixes : list of str or None, optional
        A prefix for each dict. It is only added to the names which are not unique. If
        None, the names must be unique (default is None).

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

    >>> Parameters(dict(C10=0.5), dict(C10=9.0, C20=2.0), prefixes=["a_", "b_"])
    {'a_C10': 0.5, 'b_C10': 9.0, 'C20': 2.0}
    """

    def __init__(self, *dicts, prefixes=None):
        # the locations (dict and name) of the parameters, for each of the dicts
        locations = [
            {
                name: kwargs._items[name]
                if isinstance(kwargs, Parameters)
                else (kwargs, name)
                for name in kwargs
            }
            for kwargs in dicts
        ]

        # a parameter of several dicts with the same location is not a duplicate, e.g.
        # for two frameworks with the same model
        duplicates = set()
        for i, first in enumerate(locations):
            for second in locations[i + 1 :]:
                for name in first.keys() & second.keys():
                    if first[name][0] is not second[name][0]:
                        duplicates.add(name)

        if duplicates and prefixes is None:
            raise ValueError(
                "The names of the material parameters are not unique: "
                f"{', '.join(sorted(duplicates))}."
            )

        self._items = {}
        for i, items in enumerate(locations):
            for name, location in items.items():
                prefix = prefixes[i] if name in duplicates else ""
                self._items[prefix + name] = location

    def __getitem__(self, name):
        kwargs, key = self._items[name]
        return kwargs[key]

    def __setitem__(self, name, value):
        kwargs, key = self._items[name]
        kwargs[key] = value

    def __delitem__(self, name):
        raise TypeError("Material parameters can't be deleted.")

    def __iter__(self):
        return iter(self._items)

    def __len__(self):
        return len(self._items)

    def __repr__(self):
        return repr(dict(self))
