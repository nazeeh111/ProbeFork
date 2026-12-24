"""Independent incidence policy checks."""


def require(test, message):
    if not test:
        raise ValueError(message)
