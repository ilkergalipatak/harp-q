"""Narrow sm89 driver ABI for the registered first-extent expansion only."""
import re


def check_abi(ptx,warps,shared):
    sig=re.search(r'\.entry\s+emit\s*\(([^)]*)\)\s*\.reqntid\s+128,\s*1,\s*1\s*\{',ptx)
    if (not sig or warps!=4 or shared!=0 or len(re.findall(r'\.entry\s',ptx))!=1 or
            not all(re.fullmatch(r'\.param\s+\.u64\s+\.ptr\s+\.global\s+\.align\s+1\s+emit_param_'+str(i),s.strip())
                    for i,s in enumerate(sig.group(1).split(','))) or len(sig.group(1).split(','))!=3
            or 'emit_param_2' in ptx[sig.end():]):
        raise ValueError('not the pinned two-buffer, scratch-free GPU ABI')
