"""Finite checks for the additive bound at the first unmatched order."""


def require(condition: bool, message: str) -> None:
    """Keep validation active even under optimized Python."""
    if not condition:
        raise AssertionError(message)
