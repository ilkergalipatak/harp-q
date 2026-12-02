"""Frozen redistribution of prefix-complete per-role leaves on Mistral calibration A."""
from .channel_bands import LEAF

ARMS=('base','recipient','donor','deep','wide','bf16')


def quota(arm,i):
    if arm not in ARMS or type(i)!=int or not 0<=i<32:
        raise ValueError('unknown intervention or layer')
    move=32 if i==1 else -4 if i>=24 else 0
    if arm=='wide':return (20,60+move,12,0)
    if arm=='deep' or (arm=='recipient' and i==1) or (arm=='donor' and i>=24):
        return (20,60,12+move,0)
    return (20,60,12,0)


def bill(arm):
    if arm=='bf16':raise ValueError('the original projection is not a paid prefix')
    return sum(sum(quota(arm,i)) for i in range(32))*LEAF
