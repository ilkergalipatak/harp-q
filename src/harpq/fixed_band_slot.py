"""Calibrated eight-page Mistral control; a single compressed residual bundle."""
import numpy as np
from .qlayer import micro_choices,micro_pages
from .physical_cohort import jobs

DYNAMIC='ef10856fe2f2d40ce0847f67766767ac80244c2cca30ec0b4461ac0096686146'


def cases(policy):
    if policy not in ('reload','retain'):raise ValueError('unknown fixed policy')
    return [t for t in jobs() if policy=='retain' or t[0]==4]


def calibrated_pages(ranking):
    s=np.asarray(ranking)
    if s.shape!=(924,) or s.dtype.kind not in 'iu' or s.min()<0 or s.max()>=3584 or len(np.unique(s))!=924:
        raise ValueError('expected a full 924-page calibration ranking')
    votes=np.zeros(3584,dtype='i4');votes[s]=np.arange(924,0,-1)
    return micro_pages(micro_choices(votes.reshape(448,8).sum(1))[0])


class OneBundle:
    def __init__(self):self.clear()

    def clear(self):self.live=self.pending=None

    def lookup(self,tag):
        if self.live is not None and self.live==tag:return True
        self.live=None;self.pending=tag
        return False

    def publish(self,tag):
        if tag is None or self.pending!=tag:raise ValueError('not the verified pending bundle')
        self.live=tag;self.pending=None
