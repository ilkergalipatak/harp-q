"""Freeze B1 positions and asset hashes without running/scoring a model or downloading data."""
import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from harpq.integrity import sha256_file
from harpq.w4_protocol import select_tokens, SEEDS, GPTQ_SETTINGS, UPSTREAM_COMMIT
from run_model_pilot import MODEL_REVISION, DATA_REVISION, source_commit, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', required=True, type=Path)
    p.add_argument('--train', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    commit = source_commit()
    tokenizer = AutoTokenizer.from_pretrained(a.assets/'model', local_files_only=True,
                                               trust_remote_code=False)
    data, hashes = {}, {}
    for split in ('train', 'validation', 'test'):
        path = a.train if split == 'train' else (
            a.assets/'data'/'wikitext-2-raw-v1'/f'{split}-00000-of-00001.parquet')
        hashes[split] = sha256_file(path)
        text = '\n\n'.join(pq.read_table(path, columns=['text'])['text'].to_pylist())
        data[split] = tokenizer(text, add_special_tokens=False)['input_ids']
    arrays, selection = select_tokens(data)
    a.output.mkdir()
    np.savez(a.output/'tokens.npz', **arrays)
    write_json(a.output/'protocol.json', dict(schema='harpq-w4-protocol-v1',
        source_commit=commit, model_revision=MODEL_REVISION, dataset_revision=DATA_REVISION,
        model_asset_sha256={p.name: sha256_file(p) for p in sorted((a.assets/'model').iterdir())
                            if p.is_file()}, split_sha256=hashes, selection=selection,
        split_token_counts={s: len(t) for s, t in data.items()}, calibration_seeds=SEEDS,
        calibration_tokens_per_seed=65536, targets_per_split=32768,
        tokens_sha256=sha256_file(a.output/'tokens.npz'),
        upstream_commit=UPSTREAM_COMMIT, gptq_settings=GPTQ_SETTINGS))
    print('B1 positions and assets frozen; no held-out model scoring', flush=True)


if __name__ == '__main__':
    main()
