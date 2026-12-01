"""Compare O_DIRECT→pinned→compact CUDA projections with a stripe-wise FP64 host oracle."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np

from audit_down_cell_external import PACK, require
from budget_scope import cgroup
from harpq.anchor_packets import length, read_matrix
from harpq.integrity import sha256_file
from harpq.lazy_experts import bound_bytes
from harpq.mistral_cell_pack import wire_name
from harpq.mistral_cell_reader import CellReader
from harpq.mistral_cells import decode
from harpq.mistral_packing import native_checksum
from q_gate_stripes import GPU
from screen_k_attest import CRC


def matrices(pack):
    manifest = json.loads(bound_bytes(pack/'manifest.json', PACK, 65536))
    for i in (0, 1):
        n = f'model.layers.{i}.mlp.down_proj'
        m = manifest['matrices'][n]
        require(m['shape'] == [4096, 14336])
        yield n, m


def views(pack, root):
    """Prepare once outside the read-only worker; never change a model file."""
    root.mkdir(mode=0o700)
    for n, _ in matrices(pack):
        wire = wire_name(n)
        for have in range(1, 5):
            path = root/n/str(have)
            path.mkdir(parents=True)
            for j in range(4):
                if j < have:
                    os.link(pack/f'{wire}.{j}', path/f'{wire}.{j}')
                elif j > have:
                    (path/f'{wire}.{j}').touch(exist_ok=False)


def oracle(pack, n, meta, x, crc):
    rows, cols = meta['shape']
    outputs = [np.empty((4, rows), 'f8') for _ in range(4)]
    host_x = x.astype('f8')
    for row, parts, _ in read_matrix(pack, wire_name(n), meta, 4, crc):
        require(len(parts) == 4)
        for d, out in enumerate(outputs, 1):
            out[:, row:row+128] = host_x @ decode(parts[:d], cols).astype('f8').T
    return outputs


def run(a):
    import torch
    from anchor_device import CellFused
    from harpq import mixtral_wsl as wsl

    cg = cgroup(a.gib)
    require(sha256_file(a.crc) == CRC)
    crc = native_checksum(a.crc)
    rows, cols = 4096, 14336
    x = np.random.default_rng(620475).normal(size=(4, cols)).astype('f4')
    x[1:3] = 0
    x[2, [0, -1]] = [1, -1]
    records = {}
    with wsl.gpu_lock(GPU), torch.inference_mode():
        idle = wsl.check_idle(GPU)
        wsl.verify_cuda_mask(GPU)
        device_x = torch.tensor(x[None], device='cuda')
        op = CellFused(a.library)
        pinned = torch.empty((rows//128)*cols*130, dtype=torch.uint8, pin_memory=True)
        device = torch.empty_like(pinned, device='cuda')
        for n, meta in matrices(a.pack):
            ref = oracle(a.pack, n, meta, x, crc)
            records[n] = []
            for have in range(1, 5):
                reader = CellReader(a.views/n/str(have), {n:meta}, direct=True, checksum=crc)
                try:
                    used, bill, size = reader.load(n, 4, pinned.numpy())
                finally:
                    reader.close()
                require((used, bill, size) == (have, sum(meta['size'][:have]),
                        rows//128 * sum(length(cols, j) for j in range(have))))
                buf = device[:size]
                buf.copy_(pinned[:size], non_blocking=True)
                outputs = {}
                for k in (1, 4):
                    result = op(buf, device_x[:, :k], rows, cols, used)[0].cpu().numpy()
                    expected = ref[used-1][:k]
                    delta = result.astype('f8') - expected
                    norms = np.linalg.norm(expected, axis=1)
                    rel = float(max(np.linalg.norm(delta[norms>0], axis=1)/norms[norms>0]))
                    np.testing.assert_allclose(result, expected, rtol=2e-5, atol=3e-5)
                    require(rel <= 1e-5 and (k == 1 or np.all(result[1] == 0)))
                    digest = sha256(result[0].tobytes()).hexdigest()
                    if k == 4:
                        require(digest == outputs['1']['sha'])
                    outputs[str(k)] = dict(sha=sha256(result.tobytes()).hexdigest(),
                                           max_abs=float(np.max(np.abs(delta))), max_row_rel=rel)
                records[n].append(dict(used=used, read=bill, h2d=size, outputs=outputs))
        peak = torch.cuda.max_memory_allocated()
    events = dict(line.split() for line in (cg/'memory.events').read_text().splitlines())
    require(events['oom'] == events['oom_kill'] == '0')
    return dict(pack=PACK, gpu=GPU, library=sha256_file(a.library), gib=a.gib, scope=cg.name,
                idle=idle, events=events, host_peak=int((cg/'memory.peak').read_text()),
                torch_peak=peak, layers=records, boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='cmd', required=True)
    prep, test = sub.add_parser('views'), sub.add_parser('run')
    for p in (prep, test):
        p.add_argument('pack', type=Path)
        p.add_argument('views', type=Path)
    test.add_argument('crc', type=Path)
    test.add_argument('library', type=Path)
    test.add_argument('gib', type=int, choices=(2, 4))
    args = parser.parse_args()
    if args.cmd == 'views':
        views(args.pack, args.views)
    else:
        print(json.dumps(run(args), sort_keys=True, allow_nan=False))
