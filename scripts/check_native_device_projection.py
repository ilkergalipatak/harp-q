"""Compare borrowed RTX output to both the legacy native path and a NumPy oracle."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from check_native_chunks import fixture, np, progressive_matmul


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True, type=Path)
    args = parser.parse_args()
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
        proc = subprocess.run([str(args.probe.resolve()), str(path)], text=True, capture_output=True,
                              input=json.dumps(dict(cap=8192, calls=calls)), timeout=180)
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        results = json.loads(proc.stdout)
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


if __name__ == '__main__':
    main()
