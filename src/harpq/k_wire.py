"""The observer supplies a sealed request, never another engine's answer tokens."""
from .anchor_wire import encode_request


def validate_input(raw,row,mode):
    if raw!=encode_request(row,8,mode).encode("ascii"):
        raise ValueError("wire request does not match the sealed prompt and history")
