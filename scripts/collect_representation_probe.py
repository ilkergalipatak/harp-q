#!/usr/bin/env python3
"""C2 dense FP16 teacher inputs, NOT compressed/offload performance or PPL evidence."""
import argparse
import json
from pathlib import Path
import subprocess

from w4_inputs import runtime, load_model, projection_layers, source_commit, write_json
import numpy as np
import torch

from harpq.integrity import sha256_file
from harpq.representation_protocol import matrix_names, validate_protocol, _tokens
from harpq.w4_artifacts import verify_files
from harpq.w4_protocol import diagnostic_rows


@torch.no_grad()
def collect_selected(model, windows, layers):
    """Keep only globally selected rows; check one selected invocation per window."""
    windows = _tokens(windows)
    if windows.ndim != 2 or not windows.size or model.training or not layers:
        raise ValueError('nonempty windows and selected eval teacher required')
    if any(p.device.type != 'cuda' or p.dtype != torch.float16 for p in model.parameters()):
        raise ValueError('CUDA FP16 teacher required; no fallback')
    selected = diagnostic_rows(windows.size)
    rows = {name:[] for name in layers}
    seen = set()
    window_index = 0

    def capture(name):
        def hook(module, args):
            x = args[0].detach()
            if (name in seen or tuple(x.shape) != (1,windows.shape[1],module.in_features)
                    or x.dtype != torch.float16 or x.device.type != 'cuda'
                    or not torch.isfinite(x).all().item()):
                raise ValueError('duplicate/invalid selected teacher input')
            seen.add(name)
            start = window_index*windows.shape[1]
            local = selected[(selected>=start) & (selected<start+windows.shape[1])]-start
            if len(local):
                indices = torch.as_tensor(local, device=x.device)
                rows[name].append(x[0].index_select(0,indices).float().cpu().numpy().copy())
        return hook

    handles = []
    try:
        for name,module in layers.items():
            handles.append(module.register_forward_pre_hook(capture(name)))
        for window_index,ids in enumerate(windows):
            seen.clear()
            model(torch.tensor(ids[None],dtype=torch.long,device='cuda'),use_cache=False)
            if seen != set(layers):
                raise ValueError('missing selected teacher invocation')
            if (window_index+1) % 16 == 0:
                print(json.dumps(dict(teacher_windows=window_index+1,total=len(windows))),flush=True)
    finally:
        for handle in handles:
            handle.remove()
    result = {name:np.concatenate(parts) for name,parts in rows.items()}
    if any(x.shape != (len(selected),layers[name].in_features) for name,x in result.items()):
        raise ValueError('incomplete selected input rows')
    return result


def main():
    from harpq.representation_artifacts import read_prepared

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--prepared-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    commit = source_commit()
    catalog,protocol = read_prepared(args.prepared,args.prepared_sha256)
    verify_files(catalog['model_snapshot'])
    with np.load(args.prepared.parent/'probe-tokens.npz',allow_pickle=False) as archive:
        if archive.files != ['probe']:
            raise ValueError('exact frozen probe token array required')
        windows = archive['probe']
    validate_protocol(protocol,windows)
    runtime()
    args.output.mkdir()
    model = load_model(Path(catalog['model_snapshot']['root']).parent).cuda()
    all_layers = projection_layers(model)
    samples = collect_selected(model,windows,{name:all_layers[name] for name in matrix_names()})
    entries = []
    for index,name in enumerate(matrix_names()):
        filename = f'input-{index:03d}.npz'
        with (args.output/filename).open('xb') as stream:
            np.savez(stream,samples=samples[name])
        entries.append(dict(name=name,file=filename,sha256=sha256_file(args.output/filename),
                            observed_tokens=int(windows.size),sampled_tokens=len(samples[name])))
    read_prepared(args.prepared,args.prepared_sha256)
    verify_files(catalog['model_snapshot'])
    record = dict(schema='harpq-representation-probe-v1',source_commit=commit,
        prepared_sha256=args.prepared_sha256,protocol_sha256=catalog['protocol_sha256'],
        probe_token_sha256=protocol['probe_token_sha256'],sample_rows=protocol['sample_rows'],
        teacher=protocol['teacher'],entries=entries,backend='torch_dense_fp16_teacher',
        environment=dict(torch=torch.__version__,torch_cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(),driver=subprocess.check_output(
                ['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).decode().strip()))
    write_json(args.output/'collection.json',record)
    print(json.dumps(dict(collection_sha256=sha256_file(args.output/'collection.json'))),flush=True)


if __name__ == '__main__':
    main()
