"""Run existing explicit-CUDA native probe on real calibrated matrices, all four prefixes."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader, write_chunked_container
from harpq.integrity import sha256_file
from harpq.quantization import progressive_matmul


def verify_native_cache(cache):
    """CMake -D values may have STRING or UNINITIALIZED type; require exact values."""
    entries = {}
    for line in cache.splitlines():
        if line.startswith(('#','//')) or '=' not in line or ':' not in line.split('=',1)[0]:
            continue
        key, value = line.split('=',1)
        entries[key.split(':',1)[0]] = value
    for key,value in (('HARPQ_ENABLE_CUDA','ON'),('CMAKE_CUDA_ARCHITECTURES','89'),
                      ('CMAKE_CUDA_HOST_COMPILER','/usr/bin/g++-12')):
        if entries.get(key) != value:
            raise ValueError(f'explicit native evidence gate absent: {key}={value}')


def main():
    from run_model_pilot import source_commit, write_json
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepared',required=True,type=Path)
    p.add_argument('--collection',required=True,type=Path)
    p.add_argument('--probe',required=True,type=Path)
    p.add_argument('--cmake-cache',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a = p.parse_args()
    commit = source_commit()
    verify_native_cache(a.cmake_cache.read_text())
    a.output.mkdir()
    info = json.loads((a.prepared/'inventory.json').read_text())
    collection = json.loads((a.collection/'collection.json').read_text())
    if info['collection_sha256'] != sha256_file(a.collection/'collection.json'):
        raise ValueError('candidate/activation provenance mismatch')
    records = []
    for index in (0,6):  # Real q_proj and down_proj, different input widths.
        item = info['matrices'][index]
        name = item['name']
        with ChunkedContainerReader(a.prepared/item['folder']) as reader:
            layout = reader.layout(name)
            payloads = {(s,c):reader.read_chunk(name,s,c)
                        for s in range(4) for c in range(layout.chunk_count)}
            matrix = reassemble_chunks(layout,payloads,prefix=4)
        sample = collection['entries'][index]
        if sample['name'] != name or sha256_file(a.collection/sample['file']) != sample['sha256']:
            raise ValueError('sample provenance mismatch')
        with np.load(a.collection/sample['file'],allow_pickle=False) as data:
            x = data['samples'][0].copy()
        bias = np.zeros(matrix.original_shape[0],dtype=np.float32)
        fixture = a.output/f'fixture-{index}'
        write_chunked_container(fixture,{name:matrix},metadata={'runtime_cap':262144,
            'samples':{name:{'input':x.tolist(),'bias':bias.tolist()}}})
        run = subprocess.run([str(a.probe),str(fixture)],capture_output=True,text=True,timeout=90)
        if run.returncode:
            raise RuntimeError(f'native probe failed: {run.returncode}: {run.stderr}')
        actual = json.loads(run.stdout)
        write_json(a.output/f'probe-{index}.json',actual)
        services = actual['matrices'][name]['services']
        if len(services) != 4:
            raise ValueError('missing native prefix result')
        for prefix,service in enumerate(services,1):
            expected = progressive_matmul(x,matrix,prefix=prefix)
            got = np.asarray(service['output'],dtype=np.float32)
            if service['prefix'] != prefix or not np.isfinite(got).all():
                raise ValueError('native prefix fallback or nonfinite result')
            np.testing.assert_allclose(got,expected,rtol=2e-4,atol=2e-4)
            records.append(dict(matrix=name,prefix=prefix,max_abs=float(np.max(np.abs(got-expected)))))
    write_json(a.output/'result.json',dict(source_commit=commit,checks=records,
        probe_sha256=sha256_file(a.probe),cmake_cache_sha256=sha256_file(a.cmake_cache),
        candidate_inventory_sha256=sha256_file(a.prepared/'inventory.json')))
    print('Native CUDA calibrated q/down projections: 8 all-prefix checks passed')


if __name__=='__main__':
    main()
