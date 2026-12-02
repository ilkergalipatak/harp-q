"""Recompute Q2_K decisions from model-free window scores and the archived Q4 endpoint."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from audit_conditional_up import SEAL
from audit_exact_host_ranges import LEDGERS, verified
from audit_ffn_floor import read
from audit_w2_first import evaluate
from audit_w4_activation import array
from harpq.up_importance import decide, role_decision, prefix_choice
from harpq.w4_activation import FIT
from v4_temperature_study import QREC


def receipt(name,pin):
    raw = (LEDGERS/name).read_bytes().removesuffix(b'\n')
    if sha256(raw).hexdigest() != pin:
        raise ValueError('different native receipt')
    return json.loads(raw)


def compare_native(local,native):
    np.testing.assert_allclose([local['point_pct'],local['upper95_pct'],*local['halves']],
        [native['relative_ppl_pct'],native['upper95_pct'],*native['half_ppl_pct']],atol=1e-11,rtol=0)
    if local['wins']!=native['wins']:
        raise ValueError('paired outcome mismatch')


def audit(build):
    main_pin = '77ee63411d20a62fe454868fe3db2b1c3ace73b2f132a81ea3f6f9196cf7b598'
    gate_pin = '1a6879ec30bfbd3fefb20ec6e3cc015f1680df7f5cb67f2e9d048ba6b00a1c88'
    r = receipt('mistral-up-importance.json',main_pin)
    gate = receipt('mistral-q2-role-swap.json',gate_pin)
    prefix = receipt('mistral-q2-role-prefix.json','9ff1e0f3d20fdf3eee8b7a02a596b5759739b8711b61e2ec07b6b573980eb590')
    if not (gate['parent']==main_pin and prefix['parent']==gate_pin and
            gate['size']==r['sizes'][2]==r['sizes'][3]):
        raise ValueError('different carrier or parent receipt')
    panel = build/'conditional-up-evidence-v1/panel'
    fit = build/'w4a-evidence-v1/panel'
    a = read(panel/'seal.json',SEAL)
    f = read(fit/'seal.json','620ce6ca811c5e10b82d919f9fa9d2f40f765868f89e58fe69b6f070230e0fc1')
    verified(fit/'fit.npy',FIT)
    gap = min(abs(i-j) for i in a['starts'] for j in f['panels']['fit']['starts'])
    if not (a['source']==r['source']==f['source'] and r['fit']==f['panels']['fit']['ids']==FIT and
            gap==r['min_start_distance'] and gap>=65 and a['targets']==r['targets']):
        raise ValueError('different calibration or evaluation panel')
    ext = build/'regret-proof-a/regret-q4'
    old = read(ext/'result.json',QREC['A'])
    if not (r['inputs']==a['inputs']==old['inputs'] and
            all(p[:2]==q[:2] for p,q in zip(r['arms']['q4']['parts'],old['parts'],strict=True))):
        raise ValueError('fresh Q4 predictions do not replay the external control')
    loss,_ = evaluate(ext,'q4',old['output'],array(panel/'targets.npy',a['targets']))
    rows = {k:v['row_nll'] for k,v in r['arms'].items()}
    np.testing.assert_allclose(rows['q4'],loss[:,16:].mean(1),atol=1e-12,rtol=0)
    result = decide(rows)
    for k,native in r['comparisons'].items():
        compare_native(result[k],native)
    swap = role_decision(gate['row_nll'],rows['flat'],rows['q4'])
    for k,native in gate['compare'].items():
        compare_native(swap['gate_vs_'+k],native)
    return dict(importance=result,swap=swap,prefix=prefix_choice(prefix['gate'],prefix['flat'],
                gate['row_nll'],rows['flat'],rows['q4']))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('build',type=Path)
    print(json.dumps(audit(p.parse_args().build),indent=2,sort_keys=True,allow_nan=False))
