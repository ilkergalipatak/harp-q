"""Frozen crossover for the two previously measured packet builds, not a new build."""
import json
from harpq.integrity import sha256_file
from harpq.row_clock import cases

PRIOR='8ff16166fb181b1d81839a067f7de7f101d12d6aeb1e1bacae2f07c082f4ba47'
PINS={'generic':'c4320d71745de8f250b6828ecb3804f55321800d397b05cf85041a94a99ed66e',
      'canonical':'d096ba0feb5208ddd3e38917b1ff1d7db15309f48584feedcaf46a947eef9b27'}


def packet_cases():
    return [(p,h,r,{'resident':'generic','reinvest':'canonical'}[arm]) for p,h,r,arm in cases()]


def library(root,arm):
    return root/arm/'native/cuda/libharpq_torch_projection.so'


def preflight(prior,claimed,actual):
    if prior!=PRIOR or claimed!=PINS or actual!=PINS:
        raise ValueError('wrong packet audit or native library')


def check_builds(root):
    report=root/'audit.json'
    preflight(sha256_file(report),json.loads(report.read_bytes())['builds'],
              {arm:sha256_file(library(root,arm)) for arm in PINS})


def check_pairs(runs):
    if [r['case'] for r in runs]!=list(map(list,packet_cases())):
        raise ValueError('missing or reordered cold trial')
    answer={}
    for h in (2,4):
        gains={k:[] for k in ('first','last','gap')}
        for p in (0,1):
            matches=[r for r in runs if r['case'][:2]==[p,h]]
            if len({r['signature'] for r in matches})!=1:
                raise ValueError('different input, scores, decisions or traffic across arms/repeats')
            for rep in (0,1):
                pair={r['case'][3]:r['clocks'] for r in matches if r['case'][2]==rep}
                for k,v in gains.items():
                    a,b=pair['generic'][k],pair['canonical'][k]
                    v.append(None if a is None or b is None else (a-b)/a)
        answer[h]={k:dict(reductions=v,passed=all(x is not None and x>=.05 for x in v)) for k,v in gains.items()}
    return answer
