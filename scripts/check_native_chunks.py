#!/usr/bin/env python3
"""Independent C++ decoding of real Python-written v2 chunk files."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import select
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.chunk_codec import decode_chunk
from harpq.integrity import crc32c
from harpq.quantization import progressive_matmul, quantize_progressive


def fixture(path, shapes=None, group=32, cap=8192, stages=4, cancellation=False):
    matrices, samples = {}, {}
    for name, shape in shapes or [('a/İ', (129, 257)), ('z', (3, 129))]:
        rows, cols = np.indices(shape)
        matrices[name] = quantize_progressive(((rows * 17 + cols * 11) % 31 - 15).astype(np.float32) / 8,
                                              group_size=group, stage_count=stages)
        x = ((np.arange(shape[1]) * 7 % 23 - 11) / 128).astype(np.float32)
        if cancellation:
            x[::2] *= -1
        bias = (np.arange(shape[0]) % 7 / 16).astype(np.float32)
        samples[name] = {'input': x.tolist(), 'bias': bias.tolist()}
    write_chunked_container(path, matrices, max_packet_bytes=cap, metadata={'samples': samples, 'runtime_cap': cap})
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


def corrupt_chunk(path, name, stage, chunk, codec=False):
    with ChunkedContainerReader(path) as reader:
        record = next(r for r in reader.records if r.metadata['matrix_id'] == name and
                      r.stage == stage and r.metadata['chunk_index'] == chunk)
    checksum = record.crc32c ^ 1
    if codec:
        file = path / record.pack_name
        data = bytearray(file.read_bytes())
        data[record.offset] ^= 1
        checksum = crc32c(data[record.offset:record.offset + record.length])
        file.write_bytes(data)
        manifest_change(path, lambda m: next(p for p in m['packs'] if p['name'] == record.pack_name).update(
            sha256=hashlib.sha256(data).hexdigest()))
    index_change(path, lambda r: next(e for e in r if e['id'] == record.packet_id).update(crc32c=checksum))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=Path, required=True)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--pack-hash',choices=('portable','openssl'),default='portable')
    args = parser.parse_args()
    cases = 0
    with tempfile.TemporaryDirectory(prefix='harpq-v2-native-', dir=os.environ.get('HARPQ_DIRECT_IO_TEST_DIR')) as root:
        root = Path(root)
        if not args.gpu:
            backend=subprocess.run([str(args.probe.resolve()),'--pack-hash'],capture_output=True,text=True)
            assert (backend.returncode,backend.stdout.strip())==(0,args.pack_hash), 'unexpected v2 pack verifier'
            large=root/'large-scan'
            fixture(large,shapes=[('w',(128,2048))],cap=262144)
            check=[str(args.probe.resolve()),str(large),'--sample','-','0']
            assert subprocess.run(check,capture_output=True).returncode==0
            tail=large/'refine-3.pack'
            assert tail.stat().st_size>65536
            with tail.open('r+b') as f:
                f.seek(-1,2); value=f.read(1)[0]; f.seek(-1,2); f.write(bytes([value^1]))
            corrupt=subprocess.run(check,capture_output=True,text=True)
            assert corrupt.returncode==1 and 'SHA-256 mismatch' in corrupt.stderr
            path = root / 'demand'
            fixture(path)
            with ChunkedContainerReader(path) as reader:
                table = reader.build_demand_table(hashlib.sha256((path/'manifest.json').read_bytes()).hexdigest())
            key = hashlib.sha256(table).hexdigest()
            (path/'demand.sha256').write_bytes(table)
            def query(prefix, anchor):
                return subprocess.run([str(args.probe.resolve()), str(path), '--sample', anchor, str(prefix)],
                                      text=True, capture_output=True, timeout=45)
            assert query(4, key).returncode == 0
            assert query(0, '0'*64).returncode == 1
            with (path/'refine-3.pack').open('r+b') as f:
                f.seek(8191); f.write(b'!')
            assert query(0, '-').returncode == 1
            assert query(3, key).returncode == 0
            assert query(4, key).returncode == 1
            (path/'refine-3.pack').unlink()
            assert query(3, key).returncode == 0
            (path/'base.pack').unlink()
            assert query(0, key).returncode == 1
        def run(label, mutate=lambda p: None, good=True, failure=None, **options):
            nonlocal cases
            path = root / label
            matrices, samples = fixture(path, **options)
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
                            assert len(value['matrices'][name]['services']) == layout.stage_count
                            for prefix, service in enumerate(value['matrices'][name]['services'], 1):
                                available = next((s for s in range(prefix) if not all(
                                    reader.available(name, s, c.index) for c in layout.chunks())), prefix)
                                failed = failure and failure[0] == name and failure[1] < available
                                effective = failure[1] if failed else available
                                assert service['prefix'] == effective
                                sample = samples[name]
                                expected = progressive_matmul(sample['input'], matrices[name], prefix=effective, bias=sample['bias'])
                                np.testing.assert_allclose(service['output'], expected, atol=2e-4, rtol=2e-4)
                                records = [r for r in reader.records if r.metadata['matrix_id'] == name and r.stage < effective]
                                discarded = sorted([r for r in reader.records if failed and r.metadata['matrix_id'] == name
                                                    and r.stage == effective and r.metadata['chunk_index'] <= failure[2]],
                                                   key=lambda r: r.metadata['chunk_index'])
                                logical = sum(r.length for r in records)
                                wasted_logical = sum(r.length for r in discarded)
                                wasted_h2d = sum(r.length for r in discarded[:-1])
                                physical = sum((r.length + 4095) // 4096 * 4096 for r in records + discarded)
                                assert service['reads'] == len(records) + len(discarded)
                                assert service['applied'] == logical
                                assert service['logical'] == logical + wasted_logical
                                assert service['h2d'] == logical + wasted_h2d
                                assert service['physical'] == physical
                                assert service['discarded_chunks'] == (failure[2] if failed else 0)
                                assert service['computed_chunks'] == len(records) + service['discarded_chunks']
                                assert service['wasted_logical'] == wasted_logical and service['wasted_h2d'] == wasted_h2d
                                assert service['wasted_physical'] == sum((r.length + 4095) // 4096 * 4096 for r in discarded)
                                capacity = max(c.physical_bytes for c in layout.chunks())
                                assert service['host_packet'] == service['device_packet'] == capacity <= options.get('cap', 8192)
                                assert service['validation_peak'] <= 3 * capacity
                                assert service['device_vectors'] == (layout.original_shape[1] + 2 * layout.original_shape[0] + 128) * 4
                                assert service['host_rows'] == 512
                                assert service['stop'] == (2 if failed else 0 if prefix == effective else 1)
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
            lambda m: m['matrices'][0].update(original_shape=[128, 8388608],
                padded_shape=[128, 8388608], chunk_tile_columns=65536),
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
        def symlink(path):
            (path / 'base.pack').rename(path / 'saved.pack')
            (path / 'base.pack').symlink_to('saved.pack')
        run('symlink', symlink, False)
        run('base-crc', lambda p: corrupt_chunk(p, 'a/İ', 0, 2), False)
        run('base-codec', lambda p: corrupt_chunk(p, 'a/İ', 0, 2, True), False)
        for stage in range(1, 4):
            for chunk in (0, 2, 5):
                for codec in (False, True):
                    run(f'residual-{stage}-{chunk}-{codec}',
                        lambda p, s=stage, c=chunk, codec=codec: corrupt_chunk(p, 'a/İ', s, c, codec),
                        args.gpu, failure=('a/İ', stage, chunk))
        if args.gpu:
            for shape in ((1, 1), (3, 129), (129, 7), (257, 4097), (129, 32769)):
                run(f'edges-{shape[0]}-{shape[1]}', shapes=[('wide', shape)], cap=65536)
            for group in (1, 2, 4, 8, 16, 64, 128):
                run(f'group-{group}', shapes=[('wide', (129, 257))], cap=65536, group=group, stages=2)
            run('cancellation', shapes=[('wide', (129, 32769))], cap=65536, cancellation=True)
            for stages in (1, 3):
                run(f'stages-{stages}', shapes=[('wide', (3, 129))], cap=65536, stages=stages)
            actual = subprocess.run([str(args.probe.resolve()), str(root / 'normal'), '--faults'],
                                    capture_output=True, text=True, timeout=45)
            assert actual.returncode == 0, actual.stderr
            assert all(m['fault_checks'] == 5 for m in json.loads(actual.stdout)['matrices'].values())
            cases += 1
        path = root / 'changed-after-open'
        fixture(path)
        process = subprocess.Popen([str(args.probe.resolve()), str(path), '--gate'],
                                   stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            assert select.select([process.stdout], [], [], 45)[0], 'post-open gate timed out'
            assert process.stdout.readline() == 'READY\n'
            pack = path / 'base.pack'
            data = bytearray(pack.read_bytes())
            data[-1] ^= 1
            pack.write_bytes(data)
            stdout, stderr = process.communicate('go\n', timeout=45)
            assert process.returncode == 1 and 'changed after validation' in stderr, (stdout, stderr)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate()
        cases += 1
    print(f'native v2 chunk {"GPU" if args.gpu else "CPU"}: {cases} contract cases passed')


if __name__ == '__main__':
    main()
