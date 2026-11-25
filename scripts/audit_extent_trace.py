"""Bind actual Mistral direct-read SQEs to v2 extents; export read-only QD1 replay inputs."""
import argparse
import json
from pathlib import Path
from audit_compact_budget import bound, read, require
from harpq.chunk_container import ChunkedContainerReader
from harpq.extent_runs import Packet, checked_projection, spans
from harpq.integrity import sha256_file
from harpq.mistral_quality import RECEIPT_SHA

PRIOR = 'c57f5cdfc68efbcb84079d314dcfb9b21630de785b494e3f1df30399c8ed5339'


def trace(stderr, index):
    with stderr.open() as f:
        for line in f:
            if line.startswith('harpq_extent '):
                dev, ino, off, size = map(int, line.split()[1:])
                p = index.get((dev, ino, off))
                require(p is not None and p.size == size, 'SQE does not exactly cover an indexed packet')
                yield p


def write_iolog(out, root, packets):
    files = sorted({str(root / p.pack) for p in packets})
    require(all(not any(c.isspace() for c in name) for name in files), 'fio path contains whitespace')
    with out.open('x') as f:
        print('fio version 2 iolog', file=f)
        for op in ('add', 'open'):
            for name in files:
                print(name, op, file=f)
        for p in packets:
            print(root / p.pack, 'read', p.offset, p.size, file=f)
        for name in files:
            print(name, 'close', file=f)


def catalog_index(weights):
    receipt = read(bound(weights.parent/'receipt.json', RECEIPT_SHA))
    bound(weights/'manifest.json', receipt['manifest_sha256'])
    index = {}
    with ChunkedContainerReader(weights) as reader:
        stats = {}
        for r in reader.records:
            if r.pack_name not in stats:
                stats[r.pack_name] = (weights/r.pack_name).stat()
            st = stats[r.pack_name]
            p = Packet(r.metadata['matrix_id'], r.stage, r.metadata['chunk_index'], r.pack_name,
                       r.offset, ((r.length + 4095)//4096)*4096)
            key = (st.st_dev, st.st_ino, r.offset)
            require(key not in index, 'ambiguous file identity or offset')
            index[key] = p
    return index


def run(a):
    b, d, out = a.budget.resolve(), a.run, a.out
    weights = b / 'fixtures/full/weights'
    prior = read(bound(a.audit, PRIOR))['runs']['uniform']
    old = read(bound(b/'shiftUniform/native.json', prior['native']))
    ctl = read(bound(b/'shiftUniform/scope.json', prior['scope']))
    s, u = read(d/'scope.json'), read(d/'native.json')
    for k in ('rc', 'arm', 'ids', 'host_gib', 'limit', 'swap', 'gpu_mib', 'cache_mib',
              'file_pages', 'cold_resident_pages', 'ram_layout', 'sources', 'kv_shift',
              'aligned_read_budget_bytes', 'stdout'):
        require(s[k] == ctl[k], 'scope differs: '+k)
    require(s['events']['oom'] == s['events']['oom_kill'] == 0 and 0 < s['peak'] <= s['limit']
            and ctl['cgroup'] != s['cgroup'], 'unproven independent memory scope')
    bound(d/'stdout', s['stdout'])
    for k in ('probe', 'ids', 'occupied', 'arm', 'device', 'receipt', 'logits'):
        require(u[k] == old[k], 'native differs: '+k)
    require(u['lib'] == sha256_file(a.library) and u['lib'] != old['lib'], 'not the diagnostic build')
    bound(d/'logits.npy', old['logits'])
    index = catalog_index(weights)
    observed = trace(bound(d/'stderr', s['stderr']), index)
    groups = []
    out.mkdir(mode=0o700)
    require(len(u['steps']) == len(old['steps']) == 8, 'incomplete model run')
    for g, (step, ref) in enumerate(zip(u['steps'], old['steps'], strict=True)):
        require({k:v for k,v in step.items() if k!='ns'} == {k:v for k,v in ref.items() if k!='ns'},
                'model counters or trajectory differ')
        original = [p for row in step['records'] for p in checked_projection(observed, row)]
        total = sum(p.size for p in original)
        require(total == step['block'] == step['charged'], 'kernel and native byte totals differ')
        counts = {}
        for n in (1,2,4):
            merged = list(spans(original, 1<<20, n))
            # Independent expansion: no range may add bytes, skip a packet, or change read order.
            i = 0
            for m in merged:
                end = m.offset
                while end < m.offset + m.size:
                    p = original[i]
                    require((p.pack, p.offset, p.matrix, p.stage) == (m.pack, end, m.matrix, m.stage),
                            'replay changed packet coverage')
                    end += p.size
                    i += 1
                require(end == m.offset + m.size, 'replay split an original packet')
            require(i == len(original), 'replay omitted end of trace')
            counts[str(n)] = len(merged)
            if g == 1 and n != 2:
                write_iolog(out/f'warm-{n}.iolog', weights, merged)
        groups.append(dict(group=g, bytes=total, reads=counts))
    require(next(observed,None) is None, 'unexpected trailing reads')
    return dict(groups=groups, trace=s['stderr'], library=u['lib'], logits=u['logits'],
                native=sha256_file(d/'native.json'), scope=sha256_file(d/'scope.json'),
                iolog={n:sha256_file(out/f'warm-{n}.iolog') for n in ('1','4')})


if __name__=='__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('budget','run','audit','library','out'):
        ap.add_argument('--'+name, type=Path, required=True)
    a=ap.parse_args()
    result=run(a)
    with (a.out/'extent.json').open('x') as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
    print(result['groups'])
