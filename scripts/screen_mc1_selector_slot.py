"""Price one existing optional slot in the actual midpoint MC1 request order; no clocks."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from audit_free_generation import audit as audit_generation
from audit_micro_teacher import archive, ledger, read, require
from audit_micro_wire import MAP, MANIFEST
from harpq.fixed_band_slot import calibrated_pages
from harpq.lazy_experts import bound_bytes

MID = '1c59e8250c9ed0d7bb9dc88e059fa582687845a9309e3a170139e662d588495e'
BYTES = 472 * 4096


def misses(requests):
    """Same single scratch for either policy. Rank order is not physical row order."""
    previous = None
    out = []
    for layer, parent, pages in requests:
        ids = tuple(sorted(pages))
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('invalid optional bundle')
        key = layer, parent, ids
        out.append(key != previous)
        previous = key
    return out


def cold_extents(requests):
    return [1+int(np.count_nonzero(np.diff(np.sort(pages)) != 1)) if miss else 0
            for (_,_,pages),miss in zip(requests,misses(requests),strict=True)]


def screen(d, confirm, lang, anchor):
    root = d/'replicate-midpoint-v1'
    prior = read(root/'verified.json', MID)
    manifest = anchor/'packs/manifest.json'
    require(prior == audit_generation(root, prior['ledger'], confirm, manifest, down=True, midpoint=True))
    require(prior['vs_issued_passed'] and prior['prompt_row'] == 256 and prior['horizon'] == 4)
    files = ledger(root/'receipts.sha256', prior['ledger'])
    matrices = read(manifest, MANIFEST)['matrices']
    parents = [tuple(matrices[f'model.layers.{j}.mlp.up_proj']['sha'][:2]) for j in range(32)]
    with np.load(BytesIO(bound_bytes(lang/'fit/maps.npz', MAP, 2<<20)), allow_pickle=False) as fit:
        static = [calibrated_pages(s) for s in fit['s']]
    # Prompt positions are layer-major. Each later generated ID traverses all 32 layers.
    order = [(t,j) for j in range(32) for t in range(16)] + [(t,j) for t in range(16,19) for j in range(32)]
    periods = {}
    for tag,p in prior['periods'].items():
        if '-physical-' not in tag:
            continue
        v = read(root/tag/'result.json', files[tag+'/result.json'])['panels']['own']
        _,dynamic = archive(root/tag/'own.npz', v['archive'], 19)
        groups = [v['prefill']['leaf_queue'], *(row['leaf_queue'] for row in v['steps'])]
        require([row[0] for group in groups for row in group] == [j for t,j in order])
        paid = [p['prefill_file_h2d'], *p['warm_file_h2d']]
        require(len(paid) == 4)
        prices = {}
        for policy in ('dynamic','fixed'):
            requests = [(j,parents[j],dynamic[t,j] if policy=='dynamic' else static[j]) for t,j in order]
            extents = iter(cold_extents(requests)); bills = []
            for observed,group in zip(paid,groups,strict=True):
                ranges = [next(extents) for _ in group]
                count = sum(n>0 for n in ranges)
                require(all(row[4] == BYTES for row in group))
                if policy=='dynamic':
                    require(all(n in (0,row[1]) for n,row in zip(ranges,group,strict=True)))
                saved = (len(group)-count)*BYTES
                bills.append(dict(misses=count,hits=len(group)-count,read_requests=sum(ranges),
                                  file_h2d=[v-saved for v in observed]))
            require(next(extents,None) is None)
            prices[policy] = bills
        periods[tag] = dict(measured_dynamic_file_h2d=paid, one_slot=prices)
    require(len(periods) == 4)
    return dict(parent=MID, scratch_bytes=BYTES, new_weight_files=0, modeled=True,
                physical_fixed=False, clock=False, periods=periods)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('down','confirm','lang','anchor'):p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(screen(a.down,a.confirm,a.lang,a.anchor),sort_keys=True,allow_nan=False))
