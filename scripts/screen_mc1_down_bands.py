"""Offline final-stage operator screen; no GPU calls, fit, or model-level scores."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_micro_teacher import ledger, read, require, warm_traffic
from audit_micro_wire import MANIFEST, PKG
from audit_qhost import CAP
from harpq.anchor_packets import length, read_matrix
from harpq.anchor_residency import choose_slots, expected_step
from harpq.down_generation import DOWNS, PACK, checked_down
from harpq.integrity import sha256_file
from harpq.mc1_down_bands import errors, masks, replacement, verdict
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cells import decode
from harpq.qsmall import admission_limits
from screen_down_transport import MID, physical_cells

KEYS = ('wiki', 'play')
HISTORY = '9d2ed8d62c3c214f3911992eae8ce1e35d63809fc76e04d7727a66a4daaa2239'


def captures(root):
    record = read(root/'result.json', CAP)
    xs = []
    for key in KEYS:
        p = root/(key+'-down.npz')
        require(sha256_file(p) == record['panels'][key]['down'])
        with np.load(p, allow_pickle=False) as v:
            x = v['x']
            require(x.shape == (12, 32, 14336) and x.dtype == np.float32 and np.isfinite(x).all())
            xs.append(x)
    return xs


def encode(mask):
    return [row.tobytes().hex() for row in np.packbits(mask, axis=1, bitorder='little')]


def measure(pack, capture, lib):
    from marian_encoder_stage import checksum  # authenticated native CRC, no Torch/CUDA import
    crc = checksum(lib)
    mats = read(pack/'manifest.json', PACK)['matrices']
    require(set(mats) == DOWNS)
    xs = captures(capture)
    rows = {}
    for i in range(32):
        n = f'model.layers.{i}.mlp.down_proj'
        meta = mats[n]
        depth = 4 if i in (1, 24, 29, 30) else 3
        require(meta['shape'] == [4096, 14336])
        a, b = (x[:, i] for x in xs)
        m1, s1 = masks(a, b)
        m2, s2 = masks(b, a)
        x = np.vstack((a, b)).astype('f8')
        dyn, fixed = (np.vstack(v) for v in ((m1, m2), (s1, s2)))
        sse = np.zeros((24, 3))
        count = consumed = 0
        for row, parts, size in read_matrix(pack, wire_name(n), meta, depth, crc):
            require(row == count*128 and len(parts) == depth)
            lo = decode(parts[:-1], 14336).astype('f8')
            hi = decode(parts, 14336).astype('f8')
            err = errors(x, hi-lo, dyn, fixed)
            # Independent actual partial-weight projection, not a second masked-delta call.
            if row == 0:
                for j in (0, 12):
                    target = hi @ x[j]
                    outputs = [lo @ x[j]] + [
                        np.where(np.repeat(m[j], 64), hi, lo) @ x[j] for m in (dyn, fixed)]
                    ref = [np.square(target-y).sum() for y in outputs]
                    np.testing.assert_allclose(err[j], ref, rtol=1e-9, atol=1e-16)
            sse += err
            count += 1
            consumed += size
        require(count == 32 and consumed == sum(meta['size'][:depth]))
        rows[n] = dict(depth=depth, stripes=count, bytes=consumed, stages=meta['sha'][:depth],
                       dynamic=encode(dyn), fixed=encode(fixed), errors=sse.tolist())
    return dict(pack=PACK, capture=CAP, order=list(KEYS), layers=rows)


def traffic(mid, anchor, group, mc1, history):
    mats = read(anchor, MANIFEST)['matrices']
    mats.update(read(group, PKG)['matrices'])
    down = read(mc1, PACK)['matrices']
    mats.update(checked_down(mats, down))
    mid_report = read(mid/'verified.json', MID)
    midpins = ledger(mid/'receipts.sha256', mid_report['ledger'])
    hist = read(history/'verified.json', HISTORY)
    hpins = ledger(history/'receipts.sha256', hist['receipts'])
    require(hist['qualification'] and hist['quality_gate'] is None)
    caps = {}
    by_cap = {}
    for g, gpu, actual, plan in physical_cells(mid, mats):
        slots = choose_slots(mats, plan, *admission_limits(g)[:2])
        require(not DOWNS.intersection(slots) and not DOWNS.intersection(gpu))
        savings = [0, 0]
        for n in DOWNS:
            stage = plan[n]-1
            require(stage == (3 if int(n.split('.')[2]) in (1, 24, 29, 30) else 2))
            h, c = mats[n]['shape']
            for j, v in enumerate((mats[n]['size'][stage], h//128*length(c, stage))):
                savings[j] += v-replacement()[j]
        counts = Counter(v[0] for v in slots.values())
        counts['disk'] = len(plan)-len(slots)
        base = expected_step(mats, plan, slots, True)
        for k in KEYS:
            tag = f'g{g}-physical-{k}'
            steps = read(mid/tag/'result.json', midpins[tag+'/result.json'])['panels']['own']['steps']
            bills = [list(warm_traffic(s)) for s in steps]
            require(bills == mid_report['periods'][tag]['warm_file_h2d'] and
                    all(s['sources'] == counts and s['base'] == base for s in steps))
            require(len(bills) == 3 and all(v == bills[0] and v[1] == actual for v in bills))
            before = bills[0]
            if g in by_cap:
                require(before == by_cap[g])
            by_cap[g] = before
            if g == 2:
                tag = 'g2-h007-'+k
                steps = read(history/tag/'result.json', hpins[tag+'/result.json'])['panels']['teacher']['steps']
                require(len(steps) == len(hist['rows'][k]['decode']) == 48)
                for s, v in zip(steps, hist['rows'][k]['decode'], strict=True):
                    require(s['sources'] == counts and s['base'] == base and
                            list(warm_traffic(s)) == before == v['file_h2d'])
        caps[str(g)] = dict(observed=before, modeled=[a-b for a,b in zip(before,savings,strict=True)],
                            savings=savings, fraction=[b/a for a,b in zip(before,savings,strict=True)],
                            pass_bytes=all(20*b >= a for a,b in zip(before,savings,strict=True)))
    require(set(caps) == {'2','4'})
    return down, caps


def audit(raw, mid, anchor, group, mc1, history, capture):
    down, caps = traffic(mid, anchor, group, mc1, history)
    require((raw['pack'],raw['capture'],raw['order']) == (PACK,CAP,list(KEYS)) and set(raw['layers']) == DOWNS)
    xs = captures(capture)
    sums = {k: [] for k in KEYS}
    runs = {k: [] for k in KEYS}
    for i in range(32):
        n = f'model.layers.{i}.mlp.down_proj'
        v = raw['layers'][n]
        d = 4 if i in (1,24,29,30) else 3
        require((v['depth'],v['stripes'],v['stages'],v['bytes']) ==
                (d,32,down[n]['sha'][:d],sum(down[n]['size'][:d])))
        a = np.asarray(v['errors'])
        require(a.shape == (24,3) and np.isfinite(a).all() and a.min() >= 0)
        energy = [np.square(x[:,i].astype('f8').reshape(12,224,64)).sum(2) for x in xs]
        ids = np.arange(224)
        def selected(e):
            return np.isin(ids,np.lexsort((ids,-e))[:112])
        for j,k in enumerate(KEYS):
            sl = slice(12*j,12*j+12)
            dyn = np.array([selected(e) for e in energy[j]])
            fixed = selected(energy[1-j].sum(0))[None]
            require(encode(dyn) == v['dynamic'][sl] and encode(fixed)*12 == v['fixed'][sl] and
                    len(v['dynamic']) == len(v['fixed']) == 24)
            sums[k].extend(a[sl])
            runs[k].extend((dyn[:,0] + (~dyn[:,:-1] & dyn[:,1:]).sum(1)).tolist())
    panels = {}
    for k in KEYS:
        base, dyn, fixed = np.asarray(sums[k]).sum(0)
        panels[k] = dict(cases=len(sums[k]),sse=[base,dyn,fixed],dynamic_over_truncated=dyn/base,
                         dynamic_over_fixed=dyn/fixed,mean_extents=np.mean(runs[k]),max_extents=max(runs[k]),
                         pass_error=verdict(sums[k]))
    return dict(panels=panels,caps=caps,history=HISTORY,mid=MID,pack=PACK,capture=CAP,
                advance=all(p['pass_error'] for p in panels.values()) and all(v['pass_bytes'] for v in caps.values()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command',required=True)
    m = sub.add_parser('measure')
    for n in ('pack','capture','lib'):
        m.add_argument(n,type=Path)
    a = sub.add_parser('audit')
    a.add_argument('raw',type=Path)
    a.add_argument('pin')
    for n in ('mid','anchor','group','mc1','history','capture'):
        a.add_argument(n,type=Path)
    args = vars(p.parse_args())
    if args.pop('command') == 'measure':
        out = measure(**args)
    else:
        args['raw'] = read(args['raw'],args.pop('pin'))
        out = audit(**args)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
