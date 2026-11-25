"""Replay two time-shifted, equal-packet prefill schedules with real device-resident KV."""
import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from harpq.integrity import sha256_file
from harpq.mistral_kv import catalog_cost, expected_counts, placement
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_signal import prefix
from harpq.torch_projection import ProjectionSession
from mistral_mixed_inputs import device_settings
from run_mistral_kv import check
from run_mistral_pilot import build, read, save
from run_mistral_signal import input_ids


@torch.inference_mode()
def run(previous, pilot, lib, out):
    root = pilot/'full'
    if sha256_file(root/'receipt.json') != RECEIPT_SHA:
        raise ValueError('wrong checkpoint')
    manifest = root/'weights/manifest.json'
    if sha256_file(manifest) != read(root/'receipt.json')['manifest_sha256']:
        raise ValueError('wrong catalog')
    costs = catalog_cost(read(manifest)['matrices'])
    device_settings()
    ids = torch.from_numpy(input_ids(previous, 'fit')[0, :16].copy()).cuda()
    cap = 256 << 20
    out.mkdir(mode=0o700)
    steps = {}
    for arm in ('both', 'delayed'):
        steps[arm] = []
        raw = np.empty((16, 32000), dtype='f4')
        with ProjectionSession(lib, root/'weights', cap, cap, selective_base=True) as session, ExitStack() as hooks:
            net, state, order = build(root, True, session, lib)
            cache = DynamicCache()
            for name in order:
                def prepare(_module, _args, name=name):
                    state.prefix = prefix(policy, name)
                hooks.callback(net.get_submodule(name).register_forward_pre_hook(prepare).remove)
            for i in range(16):
                policy = placement(arm, i)
                if session.resident_bytes() != ((cap, cap) if i else (0, 0)):
                    raise ValueError('unexpected residency')
                state.names.clear()
                state.counts.clear()
                result = net(input_ids=ids[i:i+1].view(1, 1), past_key_values=cache, use_cache=True)
                cache = result.past_key_values
                check(cache, 1, i+1)
                counts = dict(state.counts)
                if state.names != order or counts != expected_counts(costs, policy, i > 0):
                    raise ValueError(f'wrong actual packet schedule: {arm}, {i}, {counts}')
                raw[i] = result.logits.view(-1).cpu().numpy()
                steps[arm].append(counts)
        del net, state, cache, result
        np.save(out/(arm+'.npy'), raw, allow_pickle=False)
        print('measured', arm, '16 native steps', flush=True)
    totals = {a: dict(sum((Counter(s) for s in steps[a]), Counter())) for a in steps}
    if totals['both'] != totals['delayed']:
        raise ValueError('native matched-byte control failed')
    save(out/'report.json', dict(steps=steps, totals=totals, costs=costs, receipt=RECEIPT_SHA,
         manifest=sha256_file(manifest), library=sha256_file(lib), ids=sha256_file(previous/'inputs/fit.npy'),
         hashes={a: sha256_file(out/(a+'.npy')) for a in steps}, device=torch.cuda.get_device_name()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('previous', 'pilot', 'library', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.pilot, args.library, args.output)
