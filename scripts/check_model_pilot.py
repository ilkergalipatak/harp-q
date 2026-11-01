"""Explicit CUDA-only integration gate; absence of CUDA is a failure, never a silent skip."""
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from harpq.chunk_container import write_chunked_container
from harpq.model_pilot import load_prefix, next_token_nll
from harpq.quantization import dequantize_prefix, quantize_progressive
from run_model_pilot import measure_quality, generate_timed


assert torch.cuda.is_available(), 'CUDA integration gate requires an NVIDIA host'
torch.manual_seed(77)
config = LlamaConfig(vocab_size=64, hidden_size=128, intermediate_size=256,
                     num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2)
model = LlamaForCausalLM(config).eval().half().cuda()
windows = np.array([[1, 3, 4, 2], [8, 9, 10, 11]], dtype=np.int64)
with torch.inference_mode():
    expected = [next_token_nll(model(torch.tensor(w[None], device='cuda'),
                                    use_cache=False).logits[0].float().cpu().numpy(), w)
                for w in windows]
    measured = measure_quality(model, windows)
    assert measured['target_tokens'] == 6
    np.testing.assert_allclose(measured['nll_sum'], sum(s for s, _ in expected), rtol=2e-6)
    timed = generate_timed(model, torch.tensor(windows[:1, :2], device='cuda'), 4)
    assert len(timed['itl_ms']) == 3 and len(timed['output_token_ids']) == 4
    ids = torch.tensor(windows[:1, :2], device='cuda')
    expected_tokens = []
    for _ in range(4):
        token = model(ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
        expected_tokens.append(int(token.item()))
        ids = torch.cat((ids, token), dim=1)
    assert expected_tokens == timed['output_token_ids'], 'KV generation differs from full recompute'
    layer = model.model.layers[0].self_attn.q_proj
    matrix = quantize_progressive(layer.weight.float().cpu().numpy())
    x = torch.randn(2, 128, device='cuda', dtype=torch.float16)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / 'q'
        write_chunked_container(path, {'q': matrix})
        for prefix in range(1, 5):
            layer.weight.copy_(torch.from_numpy(load_prefix(path, 'q', prefix)).cuda())
            reference = torch.from_numpy(dequantize_prefix(matrix, prefix=prefix)).half().cuda()
            torch.testing.assert_close(layer(x), torch.nn.functional.linear(x, reference), rtol=0, atol=0)
print('CUDA pilot gate passed: NLL oracle, KV/full-context generation, v2 prefixes 1–4')
