"""Diagnose the legacy fitter or write same-format joint-fit artifacts, one matrix at a time."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from harpq.calibration import projection_errors, quantize_calibrated
from harpq.chunk_container import write_chunked_container
from harpq.integrity import sha256_file
from harpq.model_pilot import load_prefix, rtn4, storage_bytes
from harpq.quantization import quantize_progressive, dequantize_prefix
from run_model_pilot import load_model, projection_layers, source_commit, write_json


def verify_collection(assets, collection):
    info = json.loads((collection/'collection.json').read_text())
    for name,digest in info['model_asset_sha256'].items():
        if sha256_file(assets/'model'/name) != digest:
            raise ValueError(f'model asset changed: {name}')
    if sha256_file(collection/'tokens.npz') != info['tokens_sha256']:
        raise ValueError('token collection changed')
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--collection', type=Path, required=True)
    p.add_argument('--legacy-prepared', type=Path, required=True)
    p.add_argument('--method', choices=['legacy','joint','diagonal'], required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    commit = source_commit()
    info = verify_collection(a.assets,a.collection)
    a.output.mkdir()
    torch.set_num_threads(8)
    model = load_model(a.assets)
    layers = projection_layers(model)
    old = json.loads((a.legacy_prepared/'inventory.json').read_text())
    if list(layers) != [x['name'] for x in info['entries']] or list(layers) != [
            x['name'] for x in old['matrices']]:
        raise ValueError('projection coverage/order mismatch')
    entries = []
    start = time.perf_counter()
    for index,(name,layer) in enumerate(layers.items()):
        entry = info['entries'][index]
        path = a.collection/entry['file']
        if sha256_file(path) != entry['sha256']:
            raise ValueError('calibration activation hash mismatch')
        with np.load(path,allow_pickle=False) as data:
            samples,moment = data['samples'].copy(),data['m2'].copy()
        w = layer.weight.detach().float().numpy()
        if a.method == 'legacy':
            matrix = quantize_progressive(w)
            np.testing.assert_array_equal(dequantize_prefix(matrix,2),
                load_prefix(a.legacy_prepared/old['matrices'][index]['folder'], name,2))
        else:
            matrix = quantize_calibrated(w, input_second_moment=moment if a.method=='diagonal' else None)
        folder = f'matrix-{index:03d}'
        errors = [projection_errors(w,dequantize_prefix(matrix,k),samples) for k in range(1,5)]
        record = dict(name=name,folder=folder,shape=list(w.shape),prefix_errors=errors,
            moment_max_to_mean=float(moment.max()/moment.mean()) if moment.mean()>0 else 0.,
            rtn4_error=projection_errors(w,rtn4(w)[0],samples))
        if a.method != 'legacy':
            write_chunked_container(a.output/folder,{name:matrix})
            record['storage'] = [storage_bytes(a.output/folder,k) for k in range(1,5)]
            for k in range(4):
                if record['storage'][k]['selected_pack_bytes'] != old['matrices'][index]['storage'][k]['selected_pack_bytes']:
                    raise ValueError('candidate changed physical packet budget')
        write_json(a.output/f'{folder}.json',record)
        entries.append(record)
        print(json.dumps(dict(method=a.method,done=index+1,total=len(layers),name=name,
                              elapsed=time.perf_counter()-start)),flush=True)
    write_json(a.output/'inventory.json',dict(source_commit=commit,method=a.method,
        collection_sha256=sha256_file(a.collection/'collection.json'),matrices=entries,
        total_fp16_parameter_bytes=old['total_fp16_parameter_bytes'],
        unquantized_parameter_bytes=old['unquantized_parameter_bytes']))


if __name__=='__main__':
    main()
