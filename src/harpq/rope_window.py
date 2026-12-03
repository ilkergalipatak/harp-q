"""Admission contract for the optional, position-only Mistral FP32 table."""
from hashlib import sha256


def window(positions):
    if not positions or any(type(x) is not int for x in positions):
        return None
    start=positions[0]; stop=start+len(positions)
    if start<0 or stop>256 or any(x!=start+i for i,x in enumerate(positions)):
        return None
    return slice(start,stop)


def validate_table(data, pin):
    if len(data)!=2*256*128*4 or sha256(data).hexdigest()!=pin:
        raise ValueError('wrong rotary table size or digest')
