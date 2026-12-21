def test_import():
    import hyperelastic as hel

    assert hasattr(hel, "DistortionalSpace")
    assert hasattr(hel, "InvariantsFramework")
    assert hasattr(hel, "lab")
    assert hasattr(hel, "math")
    assert hasattr(hel, "models")


if __name__ == "__main__":
    test_import()
