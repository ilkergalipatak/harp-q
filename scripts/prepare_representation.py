"""Prepare the fixed C2 numerical experiment; no probe scoring, downloads or native writes."""
import json
from pathlib import Path

import numpy as np

from harpq.integrity import sha256_bytes, sha256_file
from harpq.quantization import dequantize_prefix, unpack_2bit, _matrix_to_group_blocks
from harpq.representation_diagnostic import CONDITIONS, fit_pair
from harpq.representation_artifacts import read_pair, write_pair
from harpq.representation_protocol import matrix_names, validate_protocol
from harpq.w4_artifacts import snapshot_files, verify_files


def write_json(path, value):
    with Path(path).open('x') as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')


def require_complete(entries):
    if ([e.get('name') for e in entries] != matrix_names() or any(
            e.get('a05_exact_parity') is not True or set(e.get('pairs',{})) != set(CONDITIONS)
            for e in entries)):
        raise ValueError('complete ordered21-matrix/four-condition parity coverage required')


def assert_control(pair, original):
    if pair.original_shape != original.original_shape or original.group_size != 128:
        raise ValueError('A05 control geometry mismatch')
    for i in range(2):
        codes = unpack_2bit(original.stages[i].packed_codes,np.prod(original.padded_shape))
        grouped = _matrix_to_group_blocks(codes.reshape(original.padded_shape),(128,128),128)
        expected = (grouped.reshape(-1,128)+2).astype(np.uint8)
        if (pair.indices[i].tobytes() != expected.tobytes() or
                pair.scales[i].tobytes() != original.stages[i].scales.reshape(-1).tobytes() or
                pair.decode(i+1).tobytes() != dequantize_prefix(original,i+1).tobytes()):
            raise ValueError(f'A05 code/scale/decoded parity failed at prefix{i+1}')


def prepare_matrix(root, index, name, weights, moment, baselines, original, *, source, protocol_hash):
    """One matrix at a time; original is the verified stored B1 A05 control, not a refit."""
    w, m2 = np.asarray(weights), np.asarray(moment)
    if (w.dtype != np.float32 or w.ndim != 2 or not all(w.shape) or not np.isfinite(w).all()
            or m2.dtype != np.float64 or m2.shape != (w.shape[1],) or not np.isfinite(m2).all()
            or np.any(m2 < 0) or set(baselines) != {'rtn4','grid_rtn4','gptq4'}):
        raise ValueError('invalid original weights/moments/baseline coverage')
    if any(q.dtype != np.float16 or q.shape != w.shape or not np.isfinite(q).all()
           for q in baselines.values()):
        raise ValueError('finite matching FP16 replay references required')
    folder = Path(root)/f'matrix-{index:03d}'
    folder.mkdir()
    provenance = dict(source_commit=source, protocol_sha256=protocol_hash,
        weights_sha256=sha256_bytes(np.asarray(w,dtype='<f4').tobytes()),
        moments_sha256=sha256_bytes(np.asarray(m2,dtype='<f8').tobytes()))
    reference = folder/'reference.npz'
    with reference.open('xb') as stream:
        np.savez(stream,weights=w,m2=m2,**baselines)
    entries = {}
    for condition in CONDITIONS:
        pair = fit_pair(w,condition,input_second_moment=m2)
        if condition == 'A05':
            assert_control(pair,original)
        destination = folder/condition
        write_pair(destination,pair,matrix=name,provenance=provenance)
        entries[condition] = dict(folder=str(destination.relative_to(root)),
                                 metadata_sha256=sha256_file(destination/'diagnostic.json'))
        del pair
    return dict(name=name,shape=list(w.shape),provenance=provenance,pairs=entries,
                reference_file=str(reference.relative_to(root)),reference_sha256=sha256_file(reference),
                a05_exact_parity=True)


def freeze_prepared(root, entries, model_snapshot):
    """Publish only complete, re-read and hash-verified candidates; never inspect probe errors."""
    require_complete(entries)
    root = Path(root)
    protocol = json.loads((root/'protocol.json').read_text())
    protocol_hash = sha256_file(root/'protocol.json')
    with np.load(root/'probe-tokens.npz',allow_pickle=False) as data:
        if data.files != ['probe']:
            raise ValueError('unexpected probe archive')
        validate_protocol(protocol,data['probe'])
    verify_files(model_snapshot)
    files = ['protocol.json','probe-tokens.npz']
    for index,entry in enumerate(entries):
        ref = f'matrix-{index:03d}/reference.npz'
        if entry['reference_file'] != ref or sha256_file(root/ref) != entry['reference_sha256']:
            raise ValueError('changed/misbound matrix reference')
        files.append(ref)
        with np.load(root/ref,allow_pickle=False) as data:
            if len(data.files) != 5 or set(data.files) != {'weights','m2','rtn4','grid_rtn4','gptq4'}:
                raise ValueError('incomplete local references')
            w,m2 = data['weights'],data['m2']
            if (w.dtype != np.float32 or list(w.shape) != entry['shape'] or not np.isfinite(w).all()
                    or m2.dtype != np.float64 or m2.shape != (w.shape[1],)
                    or not np.isfinite(m2).all() or np.any(m2<0)):
                raise ValueError('invalid reference geometry/moments')
            for name in ('rtn4','grid_rtn4','gptq4'):
                value = data[name]
                if value.dtype != np.float16 or value.shape != w.shape or not np.isfinite(value).all():
                    raise ValueError('invalid frozen W4 reference')
        expected = dict(source_commit=protocol['identity']['source_commit'],protocol_sha256=protocol_hash,
            weights_sha256=sha256_bytes(np.asarray(w,dtype='<f4').tobytes()),
            moments_sha256=sha256_bytes(np.asarray(m2,dtype='<f8').tobytes()))
        if expected != entry['provenance']:
            raise ValueError('reference provenance mismatch')
        for condition,info in entry['pairs'].items():
            folder = f'matrix-{index:03d}/{condition}'
            if info['folder'] != folder:
                raise ValueError('diagnostic pair path mismatch')
            pair = read_pair(root/folder,expected_sha256=info['metadata_sha256'],matrix=entry['name'],
                             condition=condition,provenance=expected)
            if list(pair.original_shape) != entry['shape']:
                raise ValueError('pair/reference shape mismatch')
            files.extend([folder+'/diagnostic.json',folder+'/arrays.npz'])
            del pair
    catalog = dict(schema='harpq-representation-catalog-v1',diagnostic_only=True,
                   source_commit=protocol['identity']['source_commit'],protocol_sha256=protocol_hash,
                   matrices=entries,model_snapshot=model_snapshot,snapshot=snapshot_files(root,files))
    write_json(root/'catalog.json',catalog)
    return catalog


def main():
    import argparse
    # Optional model dependencies stay out of NumPy-only unit tests/imports.
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer
    from safetensors.numpy import load_file
    from run_model_pilot import source_commit, load_model, projection_layers
    from w4_inputs import read_protocol
    from harpq.chunk_container import ChunkedContainerReader
    from harpq.chunk_codec import reassemble_chunks
    from harpq.integrity import verify_sha256_file
    from harpq.model_pilot import rtn4
    from harpq.representation_protocol import make_protocol
    from harpq.w4_protocol import token_hash, SEEDS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts',type=Path,required=True)
    parser.add_argument('--artifact-sha256',required=True)
    parser.add_argument('--output',type=Path,required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    source = source_commit()
    verify_sha256_file(a.artifacts,a.artifact_sha256)
    catalog = json.loads(a.artifacts.read_text())
    if catalog['schema'] != 'harpq-w4-artifact-set-v1':
        raise ValueError('B1 catalog required')
    old,c1 = Path(catalog['old']),Path(catalog['c1'])
    b1_protocol = Path(catalog['evidence']['protocol']['root'])
    info,arrays = read_protocol(b1_protocol,old,c1)
    keys = ['harpq-20261103','grid_rtn4','gptq4-20261103']
    snapshots = [catalog['artifacts'][key]['snapshot'] for key in keys]+[
        catalog['evidence']['collection-20261103'],catalog['evidence']['protocol']]
    for snapshot in snapshots:
        verify_files(snapshot)
    train = c1/'collection/data/wikitext-2-raw-v1/train-00000-of-00001.parquet'
    verify_sha256_file(train,info['split_sha256']['train'])
    tokenizer = AutoTokenizer.from_pretrained(old/'assets/model',local_files_only=True,trust_remote_code=False)
    text = '\n\n'.join(pq.read_table(train,columns=['text'])['text'].to_pylist())
    tokens = np.asarray(tokenizer(text,add_special_tokens=False)['input_ids'],dtype=np.int64)
    if len(tokens) != info['split_token_counts']['train']:
        raise ValueError('training tokenization count changed')
    for seed in SEEDS:
        block = np.asarray(info['selection']['calibration_blocks'][str(seed)])
        if token_hash(tokens[block[:,None]*512+np.arange(512)]) != token_hash(arrays[f'calibration_{seed}']):
            raise ValueError('training tokenization differs from B1')
    identity = dict(source_commit=source,b1_protocol_sha256=sha256_file(b1_protocol/'protocol.json'),
        b1_artifacts_sha256=a.artifact_sha256,train_sha256=sha256_file(train),
        model_revision=info['model_revision'],dataset_revision=info['dataset_revision'])
    protocol,windows = make_protocol(tokens,info['selection']['calibration_blocks'],identity)
    a.output.mkdir()
    write_json(a.output/'protocol.json',protocol)
    with (a.output/'probe-tokens.npz').open('xb') as stream:
        np.savez(stream,probe=windows)
    protocol_hash = sha256_file(a.output/'protocol.json')
    del tokens,arrays,text,windows,tokenizer
    torch.set_num_threads(8)
    model = load_model(old/'assets')  # CPU preparation only; not an inference memory benchmark.
    layers = projection_layers(model)
    roots = {key:Path(catalog['artifacts'][key]['snapshot']['root']) for key in keys}
    inventories = {key:json.loads((root/'inventory.json').read_text()) for key,root in roots.items()}
    collection = Path(catalog['evidence']['collection-20261103']['root'])
    teacher = json.loads((collection/'collection.json').read_text())
    if teacher['seed'] != 20261103 or [e['name'] for e in teacher['entries']] != list(layers):
        raise ValueError('teacher seed/projection coverage mismatch')
    for inventory in inventories.values():
        if [e['name'] for e in inventory['matrices']] != list(layers):
            raise ValueError('B1 inventory coverage/order mismatch')
    entries = []
    for index,name in enumerate(matrix_names()):
        original_index = list(layers).index(name)
        item = teacher['entries'][original_index]
        if item['observed_tokens'] != 65536 or item['sampled_tokens'] != 256:
            raise ValueError('incomplete reused calibration coverage')
        verify_sha256_file(collection/item['file'],item['sha256'])
        with np.load(collection/item['file'],allow_pickle=False) as data:
            moment = data['m2'].copy()  # Never consume the old diagnostic samples for fitting.
        w = layers[name].weight.detach().float().numpy()
        baselines = dict(rtn4=rtn4(w)[0].astype(np.float16))
        for key,label in [('grid_rtn4','grid_rtn4'),('gptq4-20261103','gptq4')]:
            item = inventories[key]['matrices'][original_index]
            verify_sha256_file(roots[key]/item['file'],item['sha256'])
            stored = load_file(roots[key]/item['file'])
            if set(stored) != {'weight'}:
                raise ValueError('unexpected baseline tensors')
            baselines[label] = stored['weight']
        item = inventories['harpq-20261103']['matrices'][original_index]
        with ChunkedContainerReader(roots['harpq-20261103']/item['folder']) as reader:
            layout = reader.layout(name)
            payloads = {(s,c):reader.read_chunk(name,s,c) for s in range(2) for c in range(layout.chunk_count)}
            control = reassemble_chunks(layout,payloads,prefix=2)
        del payloads
        print(json.dumps(dict(preparing=index+1,total=21,matrix=name)),flush=True)
        entries.append(prepare_matrix(a.output,index,name,w,moment,baselines,control,
                                      source=source,protocol_hash=protocol_hash))
        del w,moment,baselines,stored,control
        print(json.dumps(dict(prepared=index+1,total=21,a05_exact_parity=True)),flush=True)
    for snapshot in snapshots:
        verify_files(snapshot)
    verify_sha256_file(a.artifacts,a.artifact_sha256)
    model_snapshot = dict(root=str((old/'assets/model').resolve()),files=info['model_asset_sha256'])
    freeze_prepared(a.output,entries,model_snapshot)
    print(json.dumps(dict(prepared_catalog_sha256=sha256_file(a.output/'catalog.json'),
                          matrices=21,conditions=4,probe_scored=False)),flush=True)


if __name__ == '__main__':
    main()
