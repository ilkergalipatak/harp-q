"""Decode the synchronous native sample probe's strace; reject ambiguous model accesses."""
from pathlib import Path
import re


def sample_reads(lines, weights):
    root=str(Path(weights))+'/'
    metadata={'manifest.json','index.bin','demand.sha256'}
    seen=set();packets=[]
    for line in lines:
        if line.startswith('io_uring_enter('):raise ValueError('unexpected async reads in CPU sample')
        if root not in line:continue
        m=re.fullmatch(r'pread64\(\d+<'+re.escape(root)+r'([^/>]+)>, .*, (\d+), (\d+)\) = (\d+)',line)
        if not m or m[2]!=m[4] or int(m[2])<=0:raise ValueError('unaccounted or short model read')
        name=m[1]
        if name in metadata:seen.add(name)
        elif name.endswith('.pack'):packets.append((name,int(m[3]),int(m[2])))
        else:raise ValueError('unexpected model file')
    if seen!=metadata:raise ValueError('incomplete metadata trace')
    return packets
