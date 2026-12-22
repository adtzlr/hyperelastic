"""Run the examples of the README."""

import re
from pathlib import Path

import numpy as np

import hyperelastic as hel


def test_readme():
    readme = Path(__file__).parents[1] / "README.md"
    blocks = re.findall(r"```python\n(.*?)```", readme.read_text("utf-8"), re.DOTALL)
    assert len(blocks) == 5

    # the examples depend on each other
    namespace = {}
    for block in blocks:
        exec(block, namespace)

    # all examples have the same initial shear modulus
    neo_hooke = hel.DistortionalSpace(
        hel.InvariantsFramework(namespace["NeoHooke"](mu=1.0))
    )
    for umat in [neo_hooke, namespace["umat_vol"], namespace["umat"]]:
        assert np.isclose(umat.hessian([np.eye(3), None])[0][0, 1, 0, 1], 1.0)

    # the finite element model is stretched by 100 percent
    assert np.isclose(namespace["field"][0].values[:, 0].max(), 1.0)
