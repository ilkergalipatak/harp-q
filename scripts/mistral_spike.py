"""Post-hoc attention × MLP intervention on one fixed Mistral teacher-forced history."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess

import numpy as np

from audit_packet_clock import read
from budget_scope import save
from embedding_row_pilot import WEIGHTS, require
from harpq.integrity import sha256_file
from packet_clock import check_builds, library
from replay_packet_clock import layer_spans

LANGUAGE = '404197d807e52710402ae591c1bc966eab7b618e3b32ab782323563ea80c1b11'
SPIKE, NEWLINE = 21984, 13


def common_case(prompt, low, high):
    require(len(low) >= 6 and len(high) >= 6 and low[:5] == high[:5]
            and (low[5], high[5]) == (NEWLINE, SPIKE), 'not the frozen shared decision')
    return prompt + high[:5]


def target_spans(layer, steps, full, length):
    require(0 < length <= full, 'bad shared history length')
    return [(lo, min(hi, length), p) for lo, hi, p in layer_spans(layer, steps, full) if lo < length]


def projection_family(name):
    fields = name.split('.')
    require(len(fields) == 5 and fields[:2] == ['model','layers'] and fields[2].isdigit()
            and 0 <= int(fields[2]) < 32, 'unexpected Mistral layer')
    if fields[3] == 'self_attn' and fields[4] in ('q_proj','k_proj','v_proj','o_proj'):
        return 'attention'
    require(fields[3] == 'mlp' and fields[4] in ('up_proj','gate_proj','down_proj'), 'unexpected projection')
    return 'mlp'


def effects(gaps):
    require(set(gaps) == {'OO','QO','OQ','QQ'} and np.isfinite(list(gaps.values())).all(), 'missing factorial arm')
    base, a, m, both = (gaps[k] for k in ('OO','QO','OQ','QQ'))
    return dict(attention=a-base, mlp=m-base, interaction=both-a-m+base, total=both-base)


def run(study, matched, pilot, out):
    import torch
    from mistral_mixed_inputs import device_settings
    from run_mistral_pilot import build
    from run_mistral_quality import OriginalWeights
    from score_packet_language import inputs

    require(not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],
            text=True).strip() and torch.cuda.get_device_name() == 'NVIDIA GeForce RTX 4090','busy or wrong device')
    check_builds(matched)
    require(sha256_file(study/'language.json') == LANGUAGE,'different diagnostic source')
    language = read(study/'language.json')
    runs,pins = inputs(study)
    require(pins == language['pins'] and sha256_file(study/'language/receipt.json') == language['receipt'],
            'wrong original model trajectories')
    prompt,high,native = runs[1,4]
    require(prompt == runs[1,2][0], 'different input prompts')
    ids = common_case(prompt,runs[1,2][1],high)
    n = len(ids)
    orig_path = study/'language/p1-h4.npy'
    require(sha256_file(orig_path) == read(study/'language/receipt.json')['files'][orig_path.name], 'original changed')
    original = np.load(orig_path,mmap_mode='r',allow_pickle=False)[:n]
    require(int(original[-1].argmax()) == NEWLINE and int(native[n-1].argmax()) == SPIKE, 'wrong contrast')
    panel = read(study/'audit.json')['runs']
    index = next(i for i,r in enumerate(panel) if r['case'] == [1,4,0,'generic'])
    path = study/'panel'/f'case-{index:02d}'/'model.json'
    require(sha256_file(path) == panel[index]['model'], 'wrong high-budget schedule')
    steps = read(path)['result']['read_steps']
    spans = [target_spans(i,steps,len(native),n) for i in range(32)]
    device_settings()
    out.mkdir(mode=0o700)
    results = {}
    with ExitStack() as stack, torch.inference_mode():
        raw = OriginalWeights(pilot/'assets', stack)
        net,state,order = build(WEIGHTS,True,None,library(matched,'generic'))
        packed = state.one_matrix.source
        families = [projection_family(name) for name in order]
        require(families.count('attention') == 128 and families.count('mlp') == 96 and len(set(order)) == 224,
                'incomplete Mistral model')

        class Mixed(torch.nn.Module):
            def __init__(self,name,family):
                super().__init__()
                self.name,self.family = name,family

            def forward(self,x):
                state.names.append(self.name)
                original_weight = arm[0 if self.family == 'attention' else 1] == 'O'
                state.one_matrix.source = raw if original_weight else packed
                ranges = [(0,n,0)] if original_weight else spans[int(self.name.split('.')[2])]
                return torch.cat([state.one_matrix.linear(self.name,x[:,lo:hi],p) for lo,hi,p in ranges],dim=1)

        for name,family in zip(order,families,strict=True):
            parent,key = name.rsplit('.',1)
            setattr(net.get_submodule(parent),key,Mixed(name,family))
        x = torch.tensor([ids],device='cuda')
        for arm in ('OO','QQ','QO','OQ'):
            state.names.clear()
            y = net(input_ids=x,use_cache=False)
            require(y.past_key_values is None and state.names == order and y.logits.dtype == torch.float32
                    and y.logits.is_cuda,'wrong full-model traversal')
            scores = y.logits[0].cpu().numpy()
            require(scores.shape == (n,32000) and np.isfinite(scores).all(),'wrong score output')
            ref = {'OO':original,'QQ':native[:n]}.get(arm)
            if ref is not None:
                require(np.allclose(scores,ref,atol=.002,rtol=.002) and
                        np.array_equal(scores.argmax(1),ref.argmax(1)),'control did not reproduce archived trajectory')
            f = out/(arm+'.npy')
            with f.open('xb') as dst:
                np.save(dst,scores,allow_pickle=False)
            v = scores[-1]
            results[arm] = dict(argmax=int(v.argmax()),spike_rank=1+int((v>v[SPIKE]).sum()),
                                gap=float(v[SPIKE])-float(v[NEWLINE]),scores=sha256_file(f),
                                control_max_abs=None if ref is None else float(abs(scores-ref).max()))
            print(arm,results[arm],flush=True)
    save(out/'summary.json',dict(language=LANGUAGE,history=ids,stage_spans=spans,arms=results,
         gap_effects=effects({a:v['gap'] for a,v in results.items()})))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('study','matched','pilot','out'):
        p.add_argument(key,type=Path)
    args = p.parse_args()
    run(args.study,args.matched,args.pilot,args.out)
