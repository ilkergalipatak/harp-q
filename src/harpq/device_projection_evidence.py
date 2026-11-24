"""Fixed DP7 experiment gates. The oracle and acceptable tolerance are not supplied by a report."""
import numpy as np
from .integrity import sha256_file

CATALOG = 'ab7217d6059eec24a2427316e42ec2473769f8f850264928850858d6f6062034'
MATRICES = {0:'model.layers.0.self_attn.q_proj', 6:'model.layers.0.mlp.down_proj'}
CAP = 262144
TOL = 2e-4
CASES = frozenset((name,p,b) for name in MATRICES.values() for p in range(1,5) for b in (0,2*CAP))


def checked_file(path, expected):
    if sha256_file(path) != expected:
        raise ValueError(f'changed evidence file: {path}')
    return path


def check_cases(cases):
    if len(cases) != len(CASES) or set(cases) != CASES:
        raise ValueError('incomplete, duplicate or unexpected DP7 measurement')


def cuda_gate(cache):
    values = dict(line.split('=',1) for line in cache.splitlines()
                  if '=' in line and ':' in line.split('=',1)[0] and not line.startswith(('#','//')))
    values = {k.split(':',1)[0]:v for k,v in values.items()}
    for k,v in dict(HARPQ_ENABLE_CUDA='ON',HARPQ_ENABLE_IO_URING='ON',CMAKE_CUDA_ARCHITECTURES='89',
                    CMAKE_CUDA_HOST_COMPILER='/usr/bin/g++-12',CMAKE_CXX_COMPILER='/usr/bin/g++-12').items():
        if values.get(k) != v:
            raise ValueError(f'incorrect CUDA/SSD evidence configuration: {k}')


def compare_call(v, oracle, name, prefix, rows, cols, chunk_count, cap, budget):
    chunks = prefix*chunk_count
    size = (2*rows+128)*4+4
    expected = dict(matrix=name,requested=prefix,prefix=prefix,stop=0,discarded=0,chunks=chunks,
        workspace=size,packet_capacity=cap,gpu_reserved=budget,ram_reserved=budget,
        activation_h2d=0,activation_d2h=0,status=4*(1+chunks),host_status=4,
        input_bytes=cols*4,output_bytes=rows*4,bias_bytes=0)
    if any(type(v.get(k)) is not type(x) or v[k] != x for k,x in expected.items()):
        raise ValueError('projection identity, budget, geometry or accounting mismatch')
    weight = v.get('weights')
    if type(weight) is not int or weight < 0 or type(v.get('ssd')) is not int or v['ssd'] < 0:
        raise ValueError('missing weight traffic')
    if not budget and not (0 < weight <= v['ssd']):
        raise ValueError('zero retention did not stream weights')
    ledger = dict(weights=weight,status=4*(1+chunks),activation_h2d=0,activation_d2h=0,
                  workspace=size,published=rows*4)
    if ledger != v.get('ledger'):
        raise ValueError('independent CUDA traffic ledger mismatch')
    got = np.asarray(v['output'],dtype=np.float32)
    if (got.shape != (rows,) or oracle.shape != got.shape or
            not np.isfinite(got).all() or not np.isfinite(oracle).all() or
            not np.allclose(got,oracle,rtol=TOL,atol=TOL)):
        raise ValueError('projection failed fixed NumPy parity gate')
    return float(np.max(np.abs(got-oracle)))
