"""CUDA-only correctness gates for the unchanged original GPTQ core and modern Llama wrapper."""
import argparse
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from w4_adapter import load_upstream, grid_rtn, capture_inputs, replay_block, quantize_block


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream', required=True, type=Path)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required; no CPU/MPS fallback')
    torch.manual_seed(20261101)
    torch.set_num_threads(8)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    core, provenance = load_upstream(a.upstream)
    config = LlamaConfig(vocab_size=512, hidden_size=128, intermediate_size=256,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=64, attention_dropout=0.0)
    config._attn_implementation = 'eager'
    model = LlamaForCausalLM(config).half().cuda().eval()
    tokens = np.random.default_rng(17).integers(0, 512, size=(3, 32))
    inputs = capture_inputs(model, tokens)
    assert model.config.use_cache is True
    assert not model.model.layers[0]._forward_pre_hooks
    for ids, (hidden, kwargs) in zip(tokens, inputs):
        assert 'position_embeddings' in kwargs and kwargs['past_key_value'] is None
        for block in model.model.layers:
            hidden = replay_block(block, hidden, kwargs)
        actual = model.lm_head(model.model.norm(hidden))
        expected = model(torch.tensor(ids[None], device='cuda'), use_cache=False).logits
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    # Neither unexpected model errors nor numerical core failures may be suppressed.
    def fail(*args):
        raise ValueError('sentinel before capture')
    handle = model.model.embed_tokens.register_forward_pre_hook(fail)
    try:
        try:
            capture_inputs(model, tokens)
            raise AssertionError('unexpected error was swallowed')
        except ValueError as exc:
            assert str(exc) == 'sentinel before capture'
    finally:
        handle.remove()
    assert not model.model.layers[0]._forward_pre_hooks
    original = model.model.layers[0]
    direct = copy.deepcopy(original)
    # Independent original ordering; projections within q/k/v or gate/up have identical
    # inputs, so fitting them individually is an oracle for the grouped adapter.
    names = ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj',
             'self_attn.o_proj', 'mlp.up_proj', 'mlp.gate_proj', 'mlp.down_proj']
    expected_weights = {}
    for name in names:
        layer = direct.get_submodule(name)
        fitter = core.GPTQ(layer)
        fitter.quantizer = core.Quantizer()
        fitter.quantizer.configure(4, perchannel=True, sym=False, mse=False)
        def record(module, args, output):
            fitter.add_batch(args[0].detach(), output.detach())
        handle = layer.register_forward_hook(record)
        try:
            for hidden, kwargs in inputs:
                replay_block(direct, hidden, kwargs)
        finally:
            handle.remove()
        fitter.fasterquant(blocksize=128, percdamp=.01, groupsize=128,
                           actorder=True, static_groups=True)
        expected_weights[name] = layer.weight.clone()
        fitter.free()
    coverage = quantize_block(original, inputs, core)
    assert len(coverage) == 7 and all(v == tokens.size for v in coverage.values())
    for name in names:
        torch.testing.assert_close(original.get_submodule(name).weight,
                                   expected_weights[name], atol=0, rtol=0)
    assert all(not m._forward_hooks for m in original.modules())
    assert all(torch.isfinite(p).all() for p in original.parameters())
    # Deliberately inject an upstream failure to exercise hook cleanup.
    saved = core.GPTQ.add_batch
    core.GPTQ.add_batch = lambda *args: (_ for _ in ()).throw(RuntimeError('core sentinel'))
    try:
        try:
            quantize_block(direct, inputs, core)
            raise AssertionError('core error was swallowed')
        except RuntimeError as exc:
            assert str(exc) == 'core sentinel'
    finally:
        core.GPTQ.add_batch = saved
    assert all(not m._forward_hooks for m in direct.modules())

    weights = torch.randn(5, 256, device='cuda', dtype=torch.float16)
    weights[0] = 0
    weights[1] = weights[1].abs()
    actual = grid_rtn(weights, core)
    expected = torch.empty_like(weights)
    for start in (0, 128):
        w = weights[:, start:start+128].float()
        q = core.Quantizer()
        q.configure(4, perchannel=True, sym=False, mse=False)
        q.find_params(w, weight=True)
        assert q.scale.dtype == torch.float32
        expected[:, start:start+128] = core.quantize(w, q.scale, q.zero, q.maxq).half()
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.count_nonzero(actual[0]) == 0
    for bad in (weights.cpu(), weights[:, :129], weights.float(), weights*float('nan')):
        try:
            grid_rtn(bad, core)
            raise AssertionError('bad grid input accepted')
        except ValueError:
            pass
    print(dict(status='PASS', gpu=torch.cuda.get_device_name(0), upstream=provenance,
               tests='exact block/logit parity, direct GPTQ, affine grid, coverage, failures/cleanup'))


if __name__ == '__main__':
    main()
