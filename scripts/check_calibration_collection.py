"""CUDA gate for train-statistics collection, independent of pretrained assets."""
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from collect_calibration import collect_inputs

assert torch.cuda.is_available(), 'requires NVIDIA CUDA; no silent CPU fallback'
torch.manual_seed(18)
model = LlamaForCausalLM(LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
    num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)).eval().half().cuda()
windows = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
stats = collect_inputs(model, windows, sample_rows=4)
assert len(stats) == 7
for name, entry in stats.items():
    assert entry['count'] == 8
    np.testing.assert_allclose(entry['m2'], np.mean(entry['samples'].astype(np.float64)**2, axis=0),
                               rtol=1e-12, atol=1e-12)
    assert not dict(model.named_modules())[name]._forward_pre_hooks
np.testing.assert_array_equal(stats['model.layers.0.self_attn.q_proj']['samples'],
                              stats['model.layers.0.self_attn.k_proj']['samples'])
print('CUDA calibration collection: exact second moments, sample counts, hook cleanup pass')
