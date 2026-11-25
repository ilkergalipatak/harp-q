"""Edge-padded, multi-chunk packet reuse, with an independent NumPy oracle and late rollback."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_native_chunks import corrupt_chunk, fixture, np, progressive_matmul


def suite(probe):
    rng = np.random.default_rng(67089)
    with tempfile.TemporaryDirectory(prefix='harpq-prefill-', dir=os.getenv('HARPQ_DIRECT_IO_TEST_DIR')) as tmp:
        for broken in (False, True):
            path = Path(tmp)/str(broken)
            weights, _ = fixture(path)
            if broken:
                corrupt_chunk(path, 'a/İ', 2, 2)
            for t in (2, 3, 8):
                x = rng.normal(0, .25, (t, 257)).astype('f4')
                for p in ((4,) if broken else (1, 2, 3, 4)):
                    proc = subprocess.run([str(probe), str(path), '--prefill'], text=True, check=True,
                        input=json.dumps(dict(x=x.ravel().tolist(), tokens=t, prefix=p)), capture_output=True)
                    r = json.loads(proc.stdout)
                    effective = 2 if broken else p
                    y = np.stack([progressive_matmul(v, weights['a/İ'], prefix=effective) for v in x])
                    np.testing.assert_allclose(r['y'], y.ravel(), atol=2e-4, rtol=2e-4)
                    assert (r['effective'], r['discarded'], r['stop']) == (effective, 2*broken, 2*broken)
                    assert r['actual'] == r['scalar'], 'weights or status transferred more than once'
                    assert r['ledger'] == [0, 0, r['actual'][1], r['actual'][2], t*129*4]
                    assert r['workspace'] == 4*(t*(2*129+128)+1)
    print('15 all-prefix and late-rollback multi-row CUDA cases passed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    suite(parser.parse_args().probe.resolve())
