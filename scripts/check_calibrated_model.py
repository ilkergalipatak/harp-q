"""CUDA integration gate for calibrated same-format prefix installation."""
import json
import tempfile
from pathlib import Path
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from harpq.calibration import quantize_calibrated
from harpq.chunk_container import write_chunked_container
from harpq.quantization import dequantize_prefix
from run_model_pilot import projection_layers
from evaluate_calibration import install_prefix

assert torch.cuda.is_available(), 'NVIDIA CUDA required'
torch.manual_seed(32)
model = LlamaForCausalLM(LlamaConfig(vocab_size=64,hidden_size=128,intermediate_size=256,
    num_hidden_layers=1,num_attention_heads=4,num_key_value_heads=2)).half().eval().cuda()
matrices = {n:quantize_calibrated(m.weight.detach().float().cpu().numpy(),
                input_second_moment=np.linspace(.1,3,m.in_features)) for n,m in projection_layers(model).items()}
with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    entries = []
    for index,(name,matrix) in enumerate(matrices.items()):
        folder = f'matrix-{index:03d}'
        write_chunked_container(root/folder,{name:matrix})
        entries.append(dict(name=name,folder=folder))
    (root/'inventory.json').write_text(json.dumps(dict(matrices=entries)))
    for prefix in range(1,5):
        install_prefix(model,root,prefix)
        for name,layer in projection_layers(model).items():
            expected = torch.from_numpy(dequantize_prefix(matrices[name],prefix)).half().cuda()
            torch.testing.assert_close(layer.weight,expected,atol=0,rtol=0)
        with torch.inference_mode():
            logits = model(torch.tensor([[1,2,3,4]],device='cuda')).logits
            assert torch.isfinite(logits).all()
    before = {name:m.weight.detach().clone() for name,m in projection_layers(model).items()}
    install_prefix(model,root,2,category='mlp')
    for name,layer in projection_layers(model).items():
        if '.self_attn.' in name:
            torch.testing.assert_close(layer.weight,before[name],atol=0,rtol=0)
    (root/'inventory.json').write_text(json.dumps(dict(matrices=entries[:-1])))
    try:
        install_prefix(model,root,2)
    except ValueError:
        pass
    else:
        raise AssertionError('incomplete matrix coverage was accepted')
print('Calibrated v2 prefixes 1–4 installed exactly on CUDA; tiny-model logits finite')
