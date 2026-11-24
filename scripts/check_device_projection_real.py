"""DP7: run or independently re-audit 16 frozen TinyLlama matrix calls (no model forward)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from harpq.chunk_codec import reassemble_chunks
from harpq.chunk_container import ChunkedContainerReader
from harpq.device_projection_evidence import CAP, CATALOG, MATRICES, TOL, check_cases, checked_file, compare_call, cuda_gate
from harpq.integrity import sha256_file
from harpq.quantization import progressive_matmul


def read(p): return json.loads(p.read_text())
def write(p,v): p.write_text(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')


def frozen_inputs(catalog, index, name):
    weights = catalog['artifacts']['harpq-20261103']['snapshot']
    collection = catalog['evidence']['collection-20261103']
    def checked(s, rel): return checked_file(Path(s['root'])/rel, s['files'][rel])
    inventory = read(checked(weights,'inventory.json'))
    teacher = read(checked(collection,'collection.json'))
    entry,sample = inventory['matrices'][index],teacher['entries'][index]
    folder,filename = f'matrix-{index:03d}',f'input-{index:03d}.npz'
    if (entry['name'] != name or sample['name'] != name or entry['folder'] != folder or sample['file'] != filename
            or sample['sha256'] != collection['files'][filename]
            or inventory['collection_sha256'] != collection['files']['collection.json']):
        raise ValueError('frozen calibration, name or folder mismatch')
    files = {key:digest for key,digest in weights['files'].items() if key.startswith(folder+'/')}
    for key in files: checked(weights,key)
    path=Path(weights['root'])/folder
    with ChunkedContainerReader(path) as reader:
        names={'manifest.json','index.bin',*(p['name'] for p in reader.manifest['packs'])}
        if set(files) != {f'{folder}/{n}' for n in names}:
            raise ValueError('manifest contains an unpinned file')
        layout = reader.layout(name)
        matrix = reassemble_chunks(layout,{(s,c):reader.read_chunk(name,s,c)
            for s in range(4) for c in range(layout.chunk_count)},prefix=4)
    with np.load(checked(collection,filename),allow_pickle=False) as data:
        x=np.ascontiguousarray(data['samples'][0],dtype='<f4')
    rows,cols=layout.original_shape
    if list(layout.original_shape)!=entry['shape'] or x.shape!=(cols,) or not np.isfinite(x).all():
        raise ValueError('frozen teacher/matrix shape mismatch')
    identity=dict(files=files,teacher_archive=collection['files'][filename],
        input_row0_sha256=hashlib.sha256(x.tobytes()).hexdigest(),shape=[rows,cols],chunks=layout.chunk_count)
    return path,x,[progressive_matmul(x,matrix,prefix=p) for p in range(1,5)],identity


def compute(out, catalog, probe=None):
    cases, matrices, raw_hashes = [],{},{}
    for idx,name in MATRICES.items():
        path,x,oracle,identity=frozen_inputs(catalog,idx,name)
        matrices[name]=identity
        for budget in (0,2*CAP):
            raw=out/f'raw-{idx}-{budget}.json'
            if probe is not None:
                calls=[dict(id=name,prefix=p,x=x.tolist(),bias=[]) for p in range(1,5)]
                command=[str(probe),str(path)]
                result=subprocess.run(command,text=True,capture_output=True,timeout=240,
                    input=json.dumps(dict(cap=CAP,gpu=budget,ram=budget,calls=calls)))
                if result.returncode: raise RuntimeError(f'{name}/{budget}: {result.stderr}')
                raw.write_text(result.stdout)
            values=read(raw)
            for p,(v,y) in enumerate(zip(values,oracle,strict=True),1):
                error=compare_call(v,y,name,p,*identity['shape'],identity['chunks'],CAP,budget)
                cases.append(dict(matrix=name,prefix=p,budget=budget,max_abs=error,weights=v['weights'],
                                  ssd=v['ssd'],status=v['ledger']['status'],workspace=v['ledger']['workspace']))
            raw_hashes[raw.name]=sha256_file(raw)
    check_cases([(c['matrix'],c['prefix'],c['budget']) for c in cases])
    return dict(matrices=matrices,cases=cases,raw_sha256=raw_hashes,rtol=TOL,atol=TOL,catalog_sha256=CATALOG)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',required=True,type=Path)
    p.add_argument('--artifact-sha256',required=True,choices=[CATALOG])
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--audit',action='store_true',help='rehash pinned inputs and recompute all NumPy outputs; no CUDA execution')
    p.add_argument('--probe',type=Path)
    p.add_argument('--cmake-cache',type=Path)
    a=p.parse_args()
    catalog=read(checked_file(a.artifacts,CATALOG))
    out=a.output.resolve()
    if a.audit:
        report=read(out/'summary.json')
        cache=checked_file(out/'CMakeCache.txt',report['environment']['cmake_sha256'])
        cuda_gate(cache.read_text())
        if a.probe: checked_file(a.probe,report['environment']['binary_sha256'])
        if compute(out,catalog) != report['evidence']:
            raise ValueError('raw outputs, source payloads, numeric evidence or tolerances differ')
        print('audited 16 frozen real-matrix cases from original packages and independent NumPy')
        return
    if not a.probe or not a.cmake_cache: p.error('measurement requires --probe and --cmake-cache')
    source=Path(__file__).resolve().parents[1]
    def output(*args): return subprocess.check_output(args,text=True,cwd=source).strip()
    if output('git','status','--porcelain'): raise ValueError('measurement requires a clean source checkout')
    probe=a.probe.resolve(); cache=a.cmake_cache.resolve()
    cuda_gate(cache.read_text())
    if (f'CMAKE_HOME_DIRECTORY:INTERNAL={source}' not in cache.read_text().splitlines() or
            probe != cache.parent/'native/cuda/harpq_device_projection_probe'):
        raise ValueError('binary, cache and source checkout are not from the same build')
    environment=dict(commit=output('git','rev-parse','HEAD'),binary_sha256=sha256_file(probe),
        cmake_sha256=sha256_file(cache),gpu=output('nvidia-smi','--query-gpu=name,driver_version,memory.total',
        '--format=csv,noheader'),toolkit=output('nvcc','--version'),filesystem=output(
        'findmnt','-T',catalog['artifacts']['harpq-20261103']['snapshot']['root'],'-no','SOURCE,FSTYPE'),
        python=sys.version.split()[0],numpy=np.__version__)
    if 'RTX 4090' not in environment['gpu']: raise ValueError('wrong GPU for this evidence')
    out.mkdir(exist_ok=False)
    shutil.copyfile(cache,out/'CMakeCache.txt')
    evidence=compute(out,catalog,probe)
    report=dict(schema='harpq-device-projection-dp7-v1',environment=environment,evidence=evidence)
    write(out/'summary.json',report)
    print(f"16 checks; max_abs={max(c['max_abs'] for c in evidence['cases']):.9g}; summary_sha256={sha256_file(out/'summary.json')}")


if __name__=='__main__': main()
