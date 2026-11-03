"""CUDA-only B1 condition dispatch and exact32,768-target metric proof, using synthetic text."""
import copy
import json
import tempfile
from pathlib import Path

from run_model_pilot import projection_layers, write_json
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from harpq.chunk_container import write_chunked_container
from harpq.model_pilot import next_token_nll, rtn4
from harpq.quantization import quantize_progressive, dequantize_prefix
from harpq.w4_artifacts import artifact_plan, snapshot_files
from harpq.w4_protocol import conditions
from prepare_w4_baseline import save_dense
from w4_inputs import runtime
from evaluate_w4 import install_condition, quality_splits


@torch.no_grad()
def main():
    runtime()
    config = LlamaConfig(vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=1024)
    config._attn_implementation = 'eager'
    original = LlamaForCausalLM(config).half().eval()
    with tempfile.TemporaryDirectory(prefix='harpq-w4-eval-proof-') as tmp:
        root = Path(tmp)
        matrices, entries, files = {}, [], ['inventory.json']
        for index, (name, layer) in enumerate(projection_layers(original).items()):
            matrices[name] = quantize_progressive(layer.weight.float().numpy())
            folder = f'matrix-{index:03d}'
            write_chunked_container(root/folder, {name:matrices[name]})
            entries.append(dict(name=name, folder=folder, shape=list(layer.weight.shape)))
            files += [str(p.relative_to(root)) for p in (root/folder).iterdir() if p.is_file()]
        write_json(root/'inventory.json', dict(matrices=entries))
        save_dense(original, root/'dense', {})
        packed = dict(snapshot=snapshot_files(root, files), storage=None)
        dense = dict(snapshot=snapshot_files(root/'dense',
            ['inventory.json', *(f'matrix-{i:03d}.safetensors' for i in range(7))]), storage=None)
        plan = artifact_plan()
        catalog = dict(schema='harpq-w4-artifact-set-v1', plan=plan, artifacts={
            key: dense if key.startswith(('gptq4-', 'grid_')) else packed
            for key in {v['artifact'] for v in plan.values() if v['artifact']}})
        for condition in conditions():
            model = copy.deepcopy(original)
            install_condition(model, condition, catalog)
            for name, layer in projection_layers(model).items():
                prefix = plan[condition]['prefix']
                expected = (dequantize_prefix(matrices[name], prefix) if prefix else
                            projection_layers(original)[name].weight.float().numpy())
                if condition == 'rtn4':
                    expected = rtn4(expected)[0]
                torch.testing.assert_close(layer.weight, torch.from_numpy(expected).half(), atol=0, rtol=0)
            torch.testing.assert_close(model.model.embed_tokens.weight,
                                       original.model.embed_tokens.weight, atol=0, rtol=0)
        broken = copy.deepcopy(catalog)
        del broken['artifacts']['grid_rtn4']
        try:
            install_condition(copy.deepcopy(original), 'fp16', broken)
            raise AssertionError('partial artifact set accepted even for FP16')
        except ValueError:
            pass
        # Global marker changes are rejected even when evaluating a different candidate.
        (root/'dense'/'inventory.json').write_text('{}')
        try:
            install_condition(copy.deepcopy(original), 'fp16', catalog)
            raise AssertionError('changed candidate marker accepted')
        except ValueError:
            pass
    model = original.cuda()
    ids = np.random.default_rng(19).integers(0, 128, (64,513), dtype=np.int64)
    quality = quality_splits(model, dict(validation=ids, test=ids))
    assert all(q['target_tokens'] == 32768 for q in quality.values())
    logits = model(torch.tensor(ids[:1], device='cuda'), use_cache=False).logits[0].float().cpu().numpy()
    expected, count = next_token_nll(logits, ids[0])
    actual, observed = quality['validation']['window_nll_sum_count'][0]
    assert count == observed == 512
    np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-3)
    try:
        quality_splits(model, dict(validation=ids[:8], test=ids))
        raise AssertionError('old4096-target windows accepted')
    except ValueError:
        pass
    print('PASS: all20 dispatches, allprefix weights, unchanged shared weights, artifact barrier, B1 NLL oracle')


if __name__ == '__main__':
    main()
