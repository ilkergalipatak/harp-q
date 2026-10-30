#!/usr/bin/env python3
"""Independent C++ decoding of real Python-written v2 chunk files."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.chunk_codec import decode_chunk
from harpq.quantization import progressive_matmul, quantize_progressive


def fixture(path):
    matrices, samples = {}, {}
    for name, shape in [('a/İ', (129, 257)), ('z', (3, 129))]:
        rows, cols = np.indices(shape)
        matrices[name] = quantize_progressive(((rows * 17 + cols * 11) % 31 - 15).astype(np.float32) / 8,
                                              group_size=32)
        x = ((np.arange(shape[1]) * 7 % 23 - 11) / 128).astype(np.float32)
        bias = (np.arange(shape[0]) % 7 / 16).astype(np.float32)
        samples[name] = {'input': x.tolist(), 'bias': bias.tolist()}
    write_chunked_container(path, matrices, max_packet_bytes=8192, metadata={'samples': samples})
    return matrices, samples


def manifest_change(path, mutate):
    file = path / 'manifest.json'
    value = json.loads(file.read_text())
    mutate(value)
    file.write_text(json.dumps(value))


def index_change(path, mutate):
    with ChunkedContainerReader(path) as reader:
        records = [r.to_dict() for r in reader.records]
    mutate(records)
    data = bytearray(struct.pack('<8sHHI', b'HARPQIDX', 2, 0, len(records)))
    for record in records:
        encoded = json.dumps(record).encode()
        data += struct.pack('<I', len(encoded)) + encoded
    (path / 'index.bin').write_bytes(data)
    manifest_change(path, lambda m: m.update(packet_count=len(records), index={
        'name': 'index.bin', 'size': len(data), 'sha256': hashlib.sha256(data).hexdigest()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--gpu', action='store_true')
    args = parser.parse_args()
    cases = 0
    with tempfile.TemporaryDirectory(prefix='harpq-v2-native-', dir=os.environ.get('HARPQ_DIRECT_IO_TEST_DIR')) as root:
        root = Path(root)
        def run(label, mutate=lambda p: None, good=True):
            nonlocal cases
            path = root / label
            matrices, samples = fixture(path)
            mutate(path)
            actual = subprocess.run([str(args.probe.resolve()), str(path)], capture_output=True, text=True, timeout=45)
            if not good:
                assert actual.returncode == 1, (label, actual.returncode, actual.stderr)
            else:
                assert actual.returncode == 0, (label, actual.stderr)
                value = json.loads(actual.stdout)
                with ChunkedContainerReader(path) as reader:
                    assert value['manifest'] == reader.manifest
                    assert value['records'] == [r.to_dict() for r in reader.records]
                    for name, layout in reader.layouts.items():
                        if args.gpu:
                            for prefix, service in enumerate(value['matrices'][name]['services'], 1):
                                effective = next((s for s in range(prefix) if not all(
                                    reader.available(name, s, c.index) for c in layout.chunks())), prefix)
                                assert service['prefix'] == effective
                                sample = samples[name]
                                expected = progressive_matmul(sample['input'], matrices[name], prefix=effective, bias=sample['bias'])
                                np.testing.assert_allclose(service['output'], expected, atol=2e-4, rtol=2e-4)
                                records = [r for r in reader.records if r.metadata['matrix_id'] == name and r.stage < effective]
                                logical = sum(r.length for r in records)
                                physical = sum((r.length + 4095) // 4096 * 4096 for r in records)
                                assert service['reads'] == len(records)
                                assert service['logical'] == service['applied'] == service['h2d'] == logical
                                assert service['physical'] == physical
                                assert service['discarded_chunks'] == service['wasted_logical'] == service['wasted_h2d'] == 0
                                assert service['host_packet'] == service['device_packet'] == 8192
                                assert service['validation_peak'] <= 3 * 8192
                                assert service['stop'] == (0 if prefix == effective else 1)
                            np.testing.assert_allclose(value['matrices'][name]['no_bias'],
                                progressive_matmul(samples[name]['input'], matrices[name], prefix=1), atol=2e-4, rtol=2e-4)
                            continue
                        for chunk in layout.chunks():
                            stages = value['matrices'][name]['chunks'][chunk.index]
                            expected = 0
                            for stage in range(layout.stage_count):
                                if not reader.available(name, stage, chunk.index):
                                    break
                                decoded = decode_chunk(layout, chunk.index, stage, reader.read_chunk(name, stage, chunk.index))
                                np.testing.assert_array_equal(stages[stage]['codes'], decoded.packed_codes)
                                np.testing.assert_array_equal(stages[stage]['scales'], decoded.scales.astype(np.float32).ravel())
                                expected += 1
                            assert len(stages) == expected
            cases += 1
        run('normal')
        run('missing-optional', lambda p: (p / 'refine-2.pack').unlink())
        run('short-prefix', lambda p: index_change(p, lambda r: r.__setitem__(slice(None), [e for e in r
            if not (e['metadata']['matrix_id'] == 'z' and e['metadata']['chunk_index'] == 0 and e['stage'] > 0)])))
        run('reordered', lambda p: index_change(p, lambda r: r.reverse()))
        for i, mutate in enumerate([
            lambda m: m.update(format_version=1), lambda m: m.update(format_version=True),
            lambda m: m['matrices'][0].update(padded_shape=[256, 256]),
            lambda m: m['matrices'][0].update(chunk_tile_columns=1.0),
            lambda m: m['matrices'].append(m['matrices'][0]),
            lambda m: m['matrices'][0].update(original_shape=[2**62, 2**62]),
            lambda m: m['metadata'].update(bad='\ud800'),
            lambda m: m['index'].update(name='../index.bin'),
        ]):
            run(f'manifest-{i}', lambda p, f=mutate: manifest_change(p, f), False)
        for i, mutate in enumerate([
            lambda r: r[0].update(offset=1), lambda r: r[1].update(offset=0),
            lambda r: r[0].update(offset=2**63 - 4096), lambda r: r[0].update(length=True),
            lambda r: r[0].update(optional=True), lambda r: r[0].update(pack='../base.pack'),
            lambda r: r[0].update(dependencies=''), lambda r: r.pop(0),
            lambda r: r[0]['metadata'].update(tile_column=1),
            lambda r: r[0]['metadata'].update(code_bytes=4096.0),
            lambda r: next(e for e in r if e['stage'] == 1).update(dependencies=[]),
            lambda r: r.append(dict(r[0])),
        ]):
            run(f'index-{i}', lambda p, f=mutate: index_change(p, f), False)
        run('missing-base', lambda p: (p / 'base.pack').unlink(), False)
        run('corrupt-sha', lambda p: (p / 'refine-1.pack').write_bytes(b'x' + (p / 'refine-1.pack').read_bytes()[1:]), False)
        def fifo(path):
            (path / 'base.pack').unlink()
            os.mkfifo(path / 'base.pack')
        run('fifo', fifo, False)
    print(f'native v2 chunk {"GPU" if args.gpu else "CPU"}: {cases} contract cases passed')


if __name__ == '__main__':
    main()
