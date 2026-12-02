"""Compare disjoint, full-role service clocks; never call these model token clocks."""
from .channel_bands import LEAF
BUILD='32eb760b30458e30ce9f21513ecafedcb26922a3fb51fbbcc7ccb7fc2627ed86'

class Ticket:
    def __init__(self,identity,rc):
        if rc not in (0,1):raise ValueError('invalid native proof result')
        self.identity=identity;self.rc=rc
    def consume(self,identity):
        original,self.identity=self.identity,None
        if original is None or original!=identity:raise ValueError('crossed or reused completion proof')
        return self.rc

def check_role(req,bill,actual,witness,mode):
    submit,peak,sq,wait,cq,size=bill
    tasks,start,end=witness
    if (mode not in ('stock','barrier','ready') or req!=actual or
        not tasks==sq==cq==len(req) or not 0<=end<=start<=tasks or
        not 0<=submit<=sq or not 0<=peak<=sq or not bool(sq)==bool(submit)==bool(peak) or wait<0 or
        any(n!=z or off%LEAF or n not in (LEAF,2*LEAF) for off,n,z in req) or
        sum(r[1] for r in req)!=size or (mode!='ready' and start)):
        raise ValueError('different completions, frame checks or release policy')

def qualifies(cells):
    for row in (16,48):
        for wave in 'ab':
            r=cells[f'{row}-{wave}-ready']
            if not r['early']:return False
            for ctrl in ('stock','barrier'):
                if any(a>.9*b for a,b in zip(r['ms'],cells[f'{row}-{wave}-{ctrl}']['ms'],strict=True)):return False
    return True
