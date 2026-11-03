"""Score the frozen C2 experiment on CPU with FP64 local metrics; no refits/PPL."""
import argparse
from pathlib import Path
import platform
import subprocess

import numpy as np

from prepare_representation import write_json
from harpq.integrity import sha256_file, verify_sha256_file
from harpq.representation_artifacts import read_prepared, read_probe, read_pair
from harpq.representation_diagnostic import CONDITIONS
from harpq.representation_metrics import local_metrics, realized_statistics


def evaluate_matrix(root, entry, inputs):
    """One weight matrix and one selected teacher input at a time, never a model replay."""
    root = Path(root)
    if (inputs.dtype != np.float32 or inputs.shape != (256,entry['shape'][1])
            or not np.isfinite(inputs).all()):
        raise ValueError('exact256 finite FP32 teacher samples required')
    verify_sha256_file(root/entry['reference_file'],entry['reference_sha256'])
    with np.load(root/entry['reference_file'],allow_pickle=False) as data:
        if set(data.files) != {'weights','m2','rtn4','grid_rtn4','gptq4'}:
            raise ValueError('complete frozen weight/reference arrays required')
        w = data['weights']
        if w.dtype != np.float32 or list(w.shape) != entry['shape']:
            raise ValueError('original weight shape/dtype mismatch')
        rows,traces = [],[]
        for condition in CONDITIONS:
            binding = entry['pairs'][condition]
            pair = read_pair(root/binding['folder'],expected_sha256=binding['metadata_sha256'],
                matrix=entry['name'],condition=condition,provenance=entry['provenance'])
            for prefix in (1,2):
                rows.append(dict(matrix=entry['name'],condition=condition,prefix=prefix,
                    decode_dtype='float32',artifact_sha256=binding['metadata_sha256'],
                    metrics=local_metrics(w,pair.decode(prefix),inputs),
                    representation=realized_statistics(pair,prefix)))
            traces.append(dict(matrix=entry['name'],condition=condition,values=pair.fit_trace.tolist()))
        for condition in ('rtn4','grid_rtn4','gptq4'):
            q = data[condition]
            if q.dtype != np.float16 or q.shape != w.shape:
                raise ValueError('frozen FP16 replay baseline required')
            rows.append(dict(matrix=entry['name'],condition=condition,prefix=2,
                decode_dtype='float16',artifact_sha256=entry['reference_sha256'],
                metrics=local_metrics(w,q,inputs),representation=None))
    return rows,traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared','probe','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    for name in ('prepared-sha256','probe-sha256'):
        parser.add_argument('--'+name,required=True)
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1]
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain']).strip():
        raise RuntimeError('clean evaluation source checkout required')
    commit = subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    catalog,protocol = read_prepared(args.prepared,args.prepared_sha256)
    probe = read_probe(args.probe,args.probe_sha256,args.prepared_sha256,catalog['protocol_sha256'],protocol)
    args.output.mkdir()
    rows,traces = [],[]
    for entry,sample in zip(catalog['matrices'],probe['entries']):
        with np.load(args.probe.parent/sample['file'],allow_pickle=False) as data:
            if data.files != ['samples']:
                raise ValueError('single teacher sample array required')
            values,objectives = evaluate_matrix(args.prepared.parent,entry,data['samples'])
        rows.extend(values)
        traces.extend(objectives)
        print(f"Scored {entry['name']}: {len(values)} rows",flush=True)
    read_prepared(args.prepared,args.prepared_sha256)
    read_probe(args.probe,args.probe_sha256,args.prepared_sha256,catalog['protocol_sha256'],protocol)
    write_json(args.output/'results.json',dict(schema='harpq-representation-results-v1',
        backend='numpy_fp64_local',source_commit=commit,prepared_sha256=args.prepared_sha256,
        protocol_sha256=catalog['protocol_sha256'],collection_sha256=args.probe_sha256,
        inputs=[dict(name=e['name'],sha256=e['sha256']) for e in probe['entries']],
        rows=rows,fit_traces=traces,environment=dict(numpy=np.__version__,python=platform.python_version())))
    print('results_sha256='+sha256_file(args.output/'results.json'),flush=True)


if __name__ == '__main__':
    main()
