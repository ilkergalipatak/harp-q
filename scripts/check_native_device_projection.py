"""Compare borrowed RTX output to both the legacy native path and a NumPy oracle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_native_chunks import corrupt_chunk, fixture, np, progressive_matmul
from check_native_prefill import suite as prefill_suite


def run(probe, path, calls, gpu=0, ram=0, *, cap=8192):
    proc = subprocess.run([str(probe.resolve()), str(path)], text=True, capture_output=True,
                          input=json.dumps(dict(cap=cap, gpu=gpu, ram=ram, calls=calls)), timeout=180)
    if proc.returncode:
        raise RuntimeError(proc.stderr)
    values = json.loads(proc.stdout)
    for v in values:
        ledger = v['ledger']
        assert ledger['activation_h2d'] == ledger['activation_d2h'] == 0, ledger
        assert ledger['weights'] == v['weights'] and ledger['status'] == 4*(1+v['chunks']), ledger
        assert ledger['workspace'] == v['workspace'] and ledger['published'] == v['output_bytes'], ledger
    return values


def cache_cases(probe, root):
    path = root / 'cache'
    matrices, samples = fixture(path)
    # z/base fits the two-slot cache; a/İ does not. Repeat z immediately for
    # warm hits and alternate them to force actual eviction and bypass.
    calls = []
    for name, p in [('z',1), ('z',1), ('z',2), ('a/İ',4), ('z',1), ('z',1)]:
        s = samples[name]
        calls.append(dict(id=name, prefix=p, x=s['input'], bias=s['bias']))
    calls[2].update(bad_value='bias_inf', host_warm=True)
    calls[3].update(bad_value='input_nan')
    calls[4].update(clear=True)
    n = 0
    for g, r in ((0,0), (16384,0), (0,16384), (16384,16384)):
        values = run(probe, path, calls, g, r)
        for c, v in zip(calls, values, strict=True):
            np.testing.assert_allclose(v['output'], progressive_matmul(c['x'], matrices[c['id']],
                prefix=c['prefix'], bias=c['bias']), atol=2e-4, rtol=2e-4)
            assert v['prefix'] == c['prefix'] and v['stop'] == 0
        if g or r:
            assert values[1]['ssd'] == 0 and values[4]['ssd'] > 0
            assert values[1]['gpu_hits' if g else 'ram_hits'] > 0
            assert values[3]['evictions'] > 0 and values[3]['bypasses'] > 0
        n += len(values)
    # Late optional CRC failure: stage candidate contains partial work but must
    # never be published. Exercise cold and retained paths on the same bad pack.
    corrupt_chunk(path, 'a/İ', 2, 2)
    c = calls[3].copy()
    c.pop('bad_value')
    for g, r in ((0,0), (16384,0), (0,16384), (16384,16384)):
        for v in run(probe, path, [c,c], g, r):
            assert v['prefix'] == 2 and v['stop'] == 2 and v['discarded'] == 2
            np.testing.assert_allclose(v['output'], progressive_matmul(c['x'], matrices[c['id']],
                prefix=2, bias=c['bias']), atol=2e-4, rtol=2e-4)
            n += 1
    print(f'{n} cache/rollback calls across four budgets, including invalid-input retries')


def canonical_rollback(probe,root):
    # Owned fixture only. A down-projection tile band has TWO canonical
    # launches per stage, so the corrupt second packet tests real partial work.
    from harpq.chunk_container import ChunkedContainerReader
    path=root/'canonical-down';cap=256<<10
    matrices,samples=fixture(path,shapes=[('down',(128,14336))],group=128,cap=cap)
    with ChunkedContainerReader(path) as reader:
        assert sorted(r.length for r in reader.records if r.stage==0)==[226324,261140]
    sample=samples['down']
    calls=[dict(id='down',x=sample['input'],bias=sample['bias'],prefix=p) for p in (1,2,3,4)]
    good=run(probe,path,calls,cap=cap)
    for p,v in enumerate(good,1):
        assert (v['prefix'],v['stop'],v['chunks'])==(p,0,2*p)
        ref=progressive_matmul(sample['input'],matrices['down'],prefix=p,bias=sample['bias'])
        np.testing.assert_allclose(v['output'],ref,atol=2e-4,rtol=2e-4)
    corrupt_chunk(path,'down',2,1)
    bad,=run(probe,path,[calls[-1]],cap=cap)
    assert (bad['prefix'],bad['stop'],bad['discarded'])==(2,2,1)
    np.testing.assert_array_equal(bad['output'],good[1]['output'])
    (path/'refine-1.pack').rename(path/'withheld-residual')
    absent,=run(probe,path,[calls[-1]],cap=cap)
    assert (absent['prefix'],absent['stop'],absent['discarded'])==(1,1,0)
    np.testing.assert_array_equal(absent['output'],good[0]['output'])
    print('canonical down packets: all four prefixes, late corruption rollback, missing first residual passed')
    from hashlib import sha256
    return dict(good=[sha256(np.asarray(v['output'],dtype='<f4').tobytes()).hexdigest() for v in good],
                late=[bad['prefix'],bad['stop'],bad['discarded']],missing=[absent['prefix'],absent['stop'],absent['discarded']])


def hard_failures(probe, root):
    # Every case gets its own pack and process; never mutate a measured pack.
    cases = ('base_crc', 'base_codec', 'identity', 'ram_crc', 'arithmetic', 'allocation', 'status_copy')
    for mode in cases:
        path = root / mode
        fixture(path, shapes=[('z', (3,129))])
        if mode.startswith('base_'):
            corrupt_chunk(path, 'z', 0, 1, codec=mode == 'base_codec')
        p = subprocess.run([str(probe.resolve()), str(path), '--test-fault', mode],
                           capture_output=True, text=True, timeout=30)
        if p.returncode != 0 or p.stdout.strip() != f'{mode}: poisoned, retry rejected':
            raise AssertionError((mode, p.returncode, p.stdout, p.stderr))
    print(f'{len(cases)} device hard-failure/poison cases')


def chain_case(probe, path, matrices, samples):
    x = samples['a/İ']['input']
    expected = progressive_matmul(progressive_matmul(x, matrices['a/İ'], prefix=2), matrices['z'], prefix=3)
    p = subprocess.run([str(probe.resolve()), str(path), '--test-chain'], input=json.dumps(x),
                       text=True, capture_output=True, timeout=30)
    if p.returncode:
        raise RuntimeError(f'GPU chain: exit {p.returncode}: {p.stderr}')
    result = json.loads(p.stdout)
    np.testing.assert_allclose(result['output'], expected, rtol=2e-4, atol=2e-4)
    assert result['intermediate_readbacks'] == 0 and result['delayed_copies'] >= 7
    print('two nonblocking caller streams, one borrowed intermediate, delayed copies, NumPy parity')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True, type=Path)
    args = parser.parse_args()
    prefill_suite(args.probe.resolve())
    with tempfile.TemporaryDirectory(prefix='harpq-projection-', dir=os.getenv('HARPQ_DIRECT_IO_TEST_DIR')) as tmp:
        path = Path(tmp) / 'fixture'
        matrices, samples = fixture(path)
        rng = np.random.default_rng(20261124)
        calls = []
        for prefix in range(1, 5):
            for name, sample in samples.items():
                for mode in ('zero', 'random', 'fixed'):
                    x = np.asarray(sample['input'], dtype=np.float32)
                    if mode == 'zero':
                        x = np.zeros_like(x)
                    if mode == 'random':
                        x = rng.normal(0, 0.1, x.shape).astype(np.float32)
                    for bias in ([], sample['bias']):
                        calls.append(dict(id=name, prefix=prefix, x=x.tolist(), bias=bias,
                                          default=mode == 'fixed'))
        results = run(args.probe, path, calls)
        for call, result in zip(calls, results, strict=True):
            b = call['bias'] or None
            y = progressive_matmul(call['x'], matrices[call['id']], prefix=call['prefix'], bias=b)
            np.testing.assert_allclose(result['output'], y, rtol=2e-4, atol=2e-4)
            assert result['prefix'] == call['prefix'] and result['stop'] == 0
            assert result['activation_h2d'] == result['activation_d2h'] == 0
            assert result['host_status'] == 4 and result['status'] == 4*(1+result['chunks'])
            assert result['workspace'] == (2*y.size+128)*4+4
            assert result['input_bytes'] == 4*len(call['x']) and result['output_bytes'] == 4*y.size
            assert result['bias_bytes'] == 4*len(call['bias'])
            assert result['ssd'] >= result['weights'] > 0
        print(f'{len(results)} zero-retention native/NumPy parity cases')
        chain_case(args.probe, path, matrices, samples)
        cache_cases(args.probe, Path(tmp))
        hard_failures(args.probe, Path(tmp))
        canonical_rollback(args.probe, Path(tmp))


if __name__ == '__main__':
    main()
