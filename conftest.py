import pytest


def pytest_configure(config):
    "Render the plots of the tests and of the docstring examples off-screen."

    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:  # pragma: no cover
        pass


@pytest.fixture(autouse=True)
def _doctest_in_tmp_path(request):
    """Run the docstring examples in a temporary directory, i.e. files written by the
    examples don't end up in the working directory, and close the matplotlib-figures
    of the examples afterwards."""

    if type(request.node).__name__ != "DoctestItem":
        yield
        return

    monkeypatch = request.getfixturevalue("monkeypatch")
    monkeypatch.chdir(request.getfixturevalue("tmp_path"))

    yield

    try:
        import matplotlib.pyplot as plt

        plt.close("all")
    except ImportError:  # pragma: no cover
        pass
