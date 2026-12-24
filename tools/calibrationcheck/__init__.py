"""Independent finite calibration audit by complete response-word recursion."""


def require(test, reason):
    if not test:
        raise ValueError(reason)
