"""Required GPU 0 gate: independent FP64 expansion, actual stage opens, charges and fallback."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch

from budget_scope import cgroup
from harpq import mixtral_wsl as wsl
from harpq.anchor_packets import frame_size, length, unframe
from harpq.gate_table_reader import GateReader
from harpq.gate_table_wire import TABLE, audit_pairs, open_sidecar, open_tail
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_packing import native_checksum
from screen_k_attest import CRC
from gate_table_device import GateProjection

WIRE = '7748817699a0d9f234dc767939963d28d3d1705a330e165de75f4f360ae382c0'
GPU = 'GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8'


def reference(pack, name, meta, table, x, crc):
    rows, cols = meta['shape']
    gold = np.empty((4, len(x), rows), 'f8')
    with ExitStack() as stack:
        files = [stack.enter_context((pack/f'{name}.{d}').open('rb')) for d in range(4)]
        for r in range(0, rows, 128):
            parts = []
            parent = bytes(32)
            for d, f in enumerate(files):
                b = f.read(frame_size(cols, d))
                args = (b, name, r, cols, d, parent)
                parts.append(unframe(*args, crc) if d < 2 else open_tail(*args, TABLE, crc))
                parent = sha256(b).digest()
            hi = audit_pairs(parts[0][2*cols:])
            scales = np.repeat(np.frombuffer(parts[0], '<f2', cols).astype('f8'), 128)
            signed = np.where(hi < 2, scales, -scales)
            base = 4*(hi%2)
            anchor = base + audit_pairs(parts[1])
            p, q = map(audit_pairs, parts[2:])
            for d, mag in enumerate((base+1, anchor, table[anchor,p], table[anchor,4+4*p+q])):
                gold[d,:,r:r+128] = x @ (signed*mag).reshape(128, cols).T
    return gold


@torch.inference_mode()
def run(pack, holes, lib, crc_lib):
    cg = cgroup(4)
    m = json.loads(bound_bytes(pack/'manifest.json', WIRE, 8192))
    if m['table'] != TABLE or m['format'] != 'HQGT0001' or sha256_file(crc_lib) != CRC:
        raise ValueError('wrong witness inputs')
    crc = native_checksum(crc_lib)
    table = open_sidecar(bound_bytes(pack/'table.page', m['page'], 4096), TABLE).astype('f8')
    rng = np.random.default_rng(620479)
    x = rng.standard_normal((4,4096)).astype('f4')
    x[1:3] = 0
    x[2, [0,-1]] = [1,-1]
    mats = m['matrices']
    gold = {n: reference(pack,n,v,table,x.astype('f8'),crc) for n,v in mats.items()}
    opened = []
    watching = False
    def capture(event, args):
        if watching and event == 'open' and isinstance(args[0], str):
            opened.append((args[0], args[2]))
    sys.addaudithook(capture)
    entries = []
    with wsl.gpu_lock(GPU):
        idle = wsl.check_idle(GPU)
        wsl.verify_cuda_mask(GPU)
        op = GateProjection(lib)
        acts = torch.from_numpy(x).cuda()
        for case, depths in [('full',(1,2,3,4)), ('no-table',(4,)), ('no-w4',(4,)),
                             ('no-w6',(4,)), ('no-w8',(4,))]:
            root = pack if case == 'full' else holes/case
            reader = GateReader(root,mats,table_pin=TABLE,page_pin=m['page'],checksum=crc)
            host = torch.empty(reader.max_payload, dtype=torch.uint8, pin_memory=True)
            device = torch.empty_like(host, device='cuda')
            tab_host = torch.empty(160, dtype=torch.float16, pin_memory=True)
            device_table = None
            if not host.is_pinned() or not tab_host.is_pinned(): raise ValueError('DMA staging')
            for n,v in mats.items():
                rows,cols = v['shape']
                for d in depths:
                    opened.clear()
                    before = reader.table_bytes
                    table_was_cold = reader.table is None
                    watching = True
                    try:
                        used, disk, h2d = reader.load(n,d,host.numpy())
                    finally:
                        watching = False
                    want = {'no-w4':1,'no-w6':2,'no-table':2,'no-w8':3}.get(case,d)
                    names = [f'{n}.{i}' for i in range(min(d,2))]
                    need_table = d > 2 and case != 'no-w4' and table_was_cold
                    if need_table: names.append('table.page')
                    if d > 2 and case not in ('no-w4','no-table'):
                        names.extend(f'{n}.{i}' for i in range(2,min(d,3 if case=='no-w6' else 4)))
                    tbytes = reader.table_bytes-before
                    if ([p for p,_ in opened] != [str(root/f) for f in names] or
                        any(not flags & os.O_DIRECT for _,flags in opened) or used != want or
                        tbytes != 4096*int(need_table and case!='no-table') or
                        disk != sum(v['size'][:used]) or h2d != rows//128*sum(length(cols,j) for j in range(used))):
                        raise ValueError(('file admission or traffic discrepancy',case,n,d,opened,used,disk,h2d))
                    device[:h2d].copy_(host[:h2d], non_blocking=True)
                    tsent = 0
                    if used >= 3 and device_table is None:
                        tab_host.numpy()[:] = reader.table.ravel()
                        device_table = torch.empty_like(tab_host, device='cuda')
                        device_table.copy_(tab_host, non_blocking=True)
                        tsent = device_table.numel()*device_table.element_size()
                    got = op(device[:h2d], device_table if used>=3 else None, acts, rows, used).cpu().numpy()
                    ref = gold[n][used-1]
                    np.testing.assert_allclose(got, ref, rtol=2e-5, atol=3e-5)
                    err = got.astype('f8')-ref
                    nz = [0,2,3]
                    rel = float(max(np.linalg.norm(err[nz],axis=1)/np.linalg.norm(ref[nz],axis=1)))
                    if rel > 1e-5 or got[1].any(): raise ValueError('relative L2 / zero input')
                    entries.append(dict(name=n,case=case,request=d,used=used,opens=names,stage_file=disk,
                        stage_h2d=h2d,table_file=tbytes,table_h2d=tsent,max_abs=float(abs(err).max()),
                        row_rel=rel,output=sha256(got.tobytes()).hexdigest()))
            reader.close()
    events = dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    if events['oom']!='0' or events['oom_kill']!='0': raise ValueError('scope OOM')
    return dict(manifest=WIRE,table=TABLE,lib=sha256_file(lib),crc=CRC,gpu=GPU,idle=idle,
        torch=torch.__version__,cuda=torch.version.cuda,seed=620479,tokens_per_request=4,
        peak_host=int((cg/'memory.peak').read_text()),events=events,entries=entries)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('pack','holes','lib','crc_lib','out'): p.add_argument(k,type=Path)
    a = p.parse_args()
    result = run(a.pack,a.holes,a.lib,a.crc_lib)
    with a.out.open('x') as f: json.dump(result,f,sort_keys=True,allow_nan=False)
