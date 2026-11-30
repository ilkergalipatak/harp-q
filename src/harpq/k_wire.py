"""The observer supplies a sealed request, never another engine's answer tokens."""
from .anchor_wire import encode_request


def validate_input(raw,row,mode,horizon=8):
    if horizon not in (8,48) or raw!=encode_request(row,horizon,mode).encode("ascii"):
        raise ValueError("wire request does not match the sealed prompt and history")
