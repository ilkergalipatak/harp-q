"""Construct paired real GPU histories, transplant them, and replay identical suffix inputs."""
import argparse
from pathlib import Path

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

from evaluate_mistral_mixed import grouped_linear
from harpq.integrity import sha256_file
from harpq.mistral_kv import ARMS, assemble, placement
from harpq.mistral_quality import RECEIPT_SHA
from harpq.mistral_signal import WARM, prefix
from mistral_mixed_inputs import device_settings
from run_mistral_pilot import build, save
from run_mistral_signal import PROTOCOL, TemporalLinear, input_ids

TEMPORAL_SHA = 'a5a66197f9436e20e66086da494a39a243cbd52a0e5046bf219d8f37923efb43'


class DonorLinear(torch.nn.Module):
    def __init__(self, name, state):
        super().__init__()
        self.name, self.state = name, state
        self.prefixes = (2, prefix('attn', name))

    def forward(self, x):
        self.state.names.append(self.name)
        return grouped_linear(x, self.prefixes, lambda z, p: self.state.one_matrix.linear(self.name, z, p))


def install(net, order, factory):
    for name in order:
        parent, key = name.rsplit('.', 1)
        setattr(net.get_submodule(parent), key, factory(name))


def check(cache, rows, time):
    tensors = tuple(cache.key_cache) + tuple(cache.value_cache)
    if (cache.get_seq_length() != time or len(tensors) != 64 or any(t.shape != (rows, 8, time, 128)
            or t.dtype != torch.float32 or not t.is_cuda for t in tensors)):
        raise ValueError('incorrect GPU KV materialization')


@torch.inference_mode()
def run(previous, pilot, library, output):
    if (sha256_file(previous/'temporal.json') != TEMPORAL_SHA or
            sha256_file(pilot/'full/receipt.json') != RECEIPT_SHA):
        raise ValueError('changed checkpoint or historical control')
    ids = torch.from_numpy(input_ids(previous, 'fit')).cuda()
    device_settings()
    output.mkdir(mode=0o700)
    net, state, order = build(pilot/'full', True, None, library)
    install(net, order, lambda name: DonorLinear(name, state))
    donors = DynamicCache()
    net.model(input_ids=ids[:, :WARM].repeat(2, 1), past_key_values=donors, use_cache=True)
    check(donors, 64, WARM)
    if len(order) != 224 or state.names != order:
        raise ValueError('incomplete donor')
    norms = []
    for k, v in zip(donors.key_cache, donors.value_cache, strict=True):
        row = []
        for t in (k, v):
            a, b = t.double().chunk(2)
            row.append(float(torch.linalg.vector_norm(b-a) / torch.linalg.vector_norm(a)))
        norms.append(row)
    print('two full prompt histories ready (GPU only)', flush=True)
    for arms in (ARMS[:4], ARMS[4:]):
        cache = DynamicCache()
        for layer, (k, v) in enumerate(zip(donors.key_cache, donors.value_cache, strict=True)):
            cache.update(*assemble(k, v, layer, arms, torch.cat), layer)
        check(cache, 32*len(arms), WARM)
        initial = [placement('delayed', WARM) if arm == 'delayed' else 'w4' for arm in arms]
        install(net, order, lambda name: TemporalLinear(name, state, ['w4']*len(arms), prompts=initial))
        state.names.clear()
        h = net.model(input_ids=ids[:, WARM:-1].repeat(len(arms), 1), past_key_values=cache,
                      use_cache=True).last_hidden_state
        check(cache, 32*len(arms), 128)
        check(donors, 64, WARM)
        del cache
        if state.names != order:
            raise ValueError('incomplete suffix')
        for arm, z in zip(arms, h.chunk(len(arms)), strict=True):
            logits = net.lm_head(z)
            if logits.dtype != torch.float32 or logits.shape != (32, 120, 32000):
                raise ValueError('wrong suffix logits')
            nll = torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, WARM+1:].reshape(-1),
                                                    reduction='none').reshape(32, 120)
            d = output/arm
            d.mkdir()
            for name, t in [('logits', logits), ('nll', nll)]:
                np.save(d/(name+'.npy'), t.cpu().numpy(), allow_pickle=False)
            save(d/'report.json', dict(arm=arm, calls=len(order), logits=sha256_file(d/'logits.npy'),
                                       nll=sha256_file(d/'nll.npy')))
            del logits
        del h, z
        print('completed suffixes:', ', '.join(arms), flush=True)
    save(output/'run.json', dict(source=TEMPORAL_SHA, protocol=PROTOCOL, receipt=RECEIPT_SHA,
         ids=sha256_file(previous/'inputs/fit.npy'), library=sha256_file(library),
         device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
         relative_l2_key_value=norms, reports={a: sha256_file(output/a/'report.json') for a in ARMS}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('previous', 'pilot', 'library', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.pilot, args.library, args.output)
