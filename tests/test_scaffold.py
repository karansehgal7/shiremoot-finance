'''
Placeholder test file for Commit 1 scaffold.

Real test suite lands in Commits 2-10 as each Pillar A module's implementation
is completed. This file exists only so pytest collection succeeds on the
scaffold state — without it, pytest returns exit code 5 (no tests collected)
which fails CI.
'''


def test_scaffold_imports() -> None:
    '''Smoke test: verify the shiremoot_finance package imports cleanly.'''
    import shiremoot_finance  # noqa: F401
