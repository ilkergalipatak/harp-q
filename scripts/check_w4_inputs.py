"""CUDA proof of all-token teacher moments and globally bounded diagnostic rows."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from run_model_pilot import projection_layers
from w4_inputs import collect_teacher
from harpq.w4_protocol import diagnostic_rows


@torch.no_grad()
def main():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    torch.manual_seed(20261101)
    torch.use_deterministic_algorithms(True)
    config = LlamaConfig(vocab_size=256, hidden_size=128, intermediate_size=256,
                        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
    config._attn_implementation = 'eager'
    model = LlamaForCausalLM(config).half().cuda().eval()
    windows = np.random.default_rng(3).integers(0, 256, (5, 64))
    expected = {name: [] for name in projection_layers(model)}
    handles = []
    for name, layer in projection_layers(model).items():
        def save(module, args, name=name):
            expected[name].append(args[0].float().cpu().numpy().reshape(-1, module.in_features))
        handles.append(layer.register_forward_pre_hook(save))
    try:
        for ids in windows:
            model(torch.tensor(ids[None], device='cuda'), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    actual = collect_teacher(model, windows)
    for name, records in expected.items():
        rows = np.concatenate(records)
        assert actual[name]['count'] == windows.size
        assert actual[name]['samples'].shape == (256, rows.shape[1])
        np.testing.assert_array_equal(actual[name]['samples'], rows[diagnostic_rows(windows.size)])
        np.testing.assert_allclose(actual[name]['m2'], np.mean(rows.astype(np.float64)**2, axis=0),
                                   atol=1e-14, rtol=1e-14)
    def fail(*args):
        raise ValueError('teacher sentinel')
    handle = model.model.layers[0].mlp.register_forward_pre_hook(fail)
    try:
        try:
            collect_teacher(model, windows)
            raise AssertionError('teacher error swallowed')
        except ValueError as exc:
            assert str(exc) == 'teacher sentinel'
    finally:
        handle.remove()
    assert all(not m._forward_pre_hooks for m in model.modules())
    print('PASS: all-token FP64 moments, whole-sequence256-row cap, exact samples, hook cleanup')


if __name__ == '__main__':
    main()
