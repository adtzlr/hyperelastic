def pytest_configure(config):
    "Render the plots of the tests off-screen."

    try:
        import matplotlib

        matplotlib.use("Agg")
    except ImportError:  # pragma: no cover
        pass
