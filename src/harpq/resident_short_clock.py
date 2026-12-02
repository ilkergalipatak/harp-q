"""Comparable positions from the registered 16+48 external history profiler."""
import re
from .qconfirm import check_placement


def decode_times(log):
    check_placement({},33,log)
    steps = [tuple(map(int,m)) for m in re.findall(r"^history_step (\d+) (\d+) (\d+)$",log,re.M)]
    if [(p,n) for p,n,_ in steps]!=[(0,16)]+[(j,1) for j in range(16,64)] or any(t<=0 for _,_,t in steps):
        raise ValueError("incomplete, misordered or nonpositive native timing trace")
    return [ns/1e6 for _,_,ns in steps[1:9]]
