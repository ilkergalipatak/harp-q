"""Measured I/O, graph continuity, and proof traffic for the fixed layer-16 experiment."""
import re


def check_step(r,j):
    n=16 if j==0 else 1
    size=33030144
    if (type(j)!=int or not 0<=j<=8 or r['j']!=j or r['tokens']!=n
            or r['read']!=([1,size] if not j else [0,0])
            or r['hits']!=([0,0] if not j else [1,size]) or r['h2d']!=[1,size]
            or r['next_same'] is not True or r['d2h']!=[4*n*14336,4*n*4096]
            or not all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('input','output'))):
        raise ValueError('wrong layer-16 projection or transfer ledger')
