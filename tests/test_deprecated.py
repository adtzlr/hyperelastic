import pytest

import hyperelastic as hel


def test_deprecated_generalized_invariants_model():
    with pytest.warns(DeprecationWarning):
        model = hel.models.stretches.GeneralizedInvariantsModel

    tod = hel.models.invariants.ThirdOrderDeformation(C10=0.5, strain=True)
    adapter = model(tod, fun=hel.models.generalized.strain, exponent=1.4)
    assert hasattr(adapter, "gradient")

    with pytest.raises(AttributeError):
        hel.models.stretches.DoesNotExist
