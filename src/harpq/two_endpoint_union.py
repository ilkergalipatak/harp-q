"""A mask-independent compiled bank for the two supported Mistral group endpoints."""
from .middle_seekable import recipe


def members(group):
    return recipe(group, False)


def wanted(group, high, cached_even_terminal):
    _, upgrade = members(group)
    if cached_even_terminal and upgrade != (2,):
        raise ValueError("only even-layer terminals can be resident in this comparison")
    return (0, 1) if high and not cached_even_terminal else (0,)
