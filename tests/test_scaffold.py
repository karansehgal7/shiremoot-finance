"""
Placeholder test file for Commit 1 scaffold.

Real test suite lands in Commits 2-10 as each Pillar A module is completed.
This exists so pytest collection succeeds on the scaffold state.
"""


def test_scaffold_package_imports() -> None:
    """Smoke test: shiremoot_finance package imports cleanly."""
    import shiremoot_finance
    assert shiremoot_finance.__version__ == "0.1.0a1"


def test_scaffold_package_metadata() -> None:
    """Smoke test: package metadata is present."""
    import shiremoot_finance
    assert shiremoot_finance.__author__ == "Karan Sehgal"
    assert shiremoot_finance.__license__ == "Proprietary"
