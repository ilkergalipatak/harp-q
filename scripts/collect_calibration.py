"""Collect teacher inputs using TRAIN only; freeze disjoint evaluation IDs without scoring."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from harpq.integrity import sha256_file
from harpq.model_pilot import token_windows
from run_model_pilot import DATA_REVISION, load_model, projection_layers, source_commit, write_json


@torch.inference_mode()
def collect_inputs(model, windows, sample_rows=64):
    layers = projection_layers(model)
    if not 1 <= sample_rows <= windows.shape[1]:
        raise ValueError('sample row count outside window')
    result = {name: dict(sum2=np.zeros(layer.in_features, dtype=np.float64),
                         count=0, rows=[]) for name, layer in layers.items()}
    def hook(name):
        def capture(module, args):
            x = args[0].detach().float().reshape(-1, module.in_features).cpu().numpy()
            if not np.isfinite(x).all():
                raise ValueError('nonfinite teacher inputs')
            result[name]['sum2'] += np.sum(x.astype(np.float64)**2, axis=0)
            result[name]['count'] += len(x)
            indices = np.linspace(0, len(x)-1, sample_rows, dtype=np.int64)
            result[name]['rows'].append(x[indices].copy())
        return capture
    handles = [module.register_forward_pre_hook(hook(name)) for name, module in layers.items()]
    try:
        for window in windows:
            model(torch.tensor(window[None], dtype=torch.long, device='cuda'), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return {name: dict(m2=s['sum2']/s['count'], count=s['count'],
                        samples=np.concatenate(s['rows'])) for name, s in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    commit = source_commit()
    if not torch.cuda.is_available():
        raise RuntimeError('NVIDIA CUDA required')
    args.output.mkdir()
    train = Path(hf_hub_download('Salesforce/wikitext',
        'wikitext-2-raw-v1/train-00000-of-00001.parquet', repo_type='dataset',
        revision=DATA_REVISION, token=False, local_dir=args.output/'data'))
    tokenizer = AutoTokenizer.from_pretrained(args.assets/'model', local_files_only=True,
                                               trust_remote_code=False)
    data, hashes = {}, {}
    for split in ('train', 'validation', 'test'):
        path = train if split == 'train' else (
            args.assets/'data'/'wikitext-2-raw-v1'/f'{split}-00000-of-00001.parquet')
        text = '\n\n'.join(pq.read_table(path, columns=['text'])['text'].to_pylist())
        data[split] = tokenizer(text, add_special_tokens=False)['input_ids']
        hashes[split] = sha256_file(path)
    calibration = token_windows(data['train'], 511, 4)
    validation = token_windows(data['validation'], 512, 8)
    fresh_test = token_windows(data['test'], 512, 16)[8:]
    np.savez(args.output/'tokens.npz', calibration=calibration,
             validation=validation, fresh_test=fresh_test)
    torch.set_num_threads(8)
    model = load_model(args.assets).cuda()
    stats = collect_inputs(model, calibration)
    entries = []
    for index, (name, entry) in enumerate(stats.items()):
        filename = f'input-{index:03d}.npz'
        np.savez(args.output/filename, m2=entry['m2'], samples=entry['samples'])
        entries.append(dict(name=name, file=filename, sha256=sha256_file(args.output/filename),
                            observed_tokens=entry['count'], sampled_tokens=len(entry['samples'])))
    write_json(args.output/'collection.json', dict(source_commit=commit, dataset_revision=DATA_REVISION,
        split_sha256=hashes, tokens_sha256=sha256_file(args.output/'tokens.npz'),
        calibration_ids_sha256=hashlib.sha256(calibration.astype('<i8').tobytes()).hexdigest(),
        entries=entries, model_asset_sha256={p.name:sha256_file(p) for p in (args.assets/'model').iterdir()
                                            if p.is_file()}))
    print(f'Train only: {calibration.size} tokens, {len(entries)} projection statistics; no evaluation run')


if __name__ == '__main__':
    main()
