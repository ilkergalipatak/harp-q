"""Qualify the BF16 source trajectory on old inputs only. No G11 IDs or model scores."""
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from safetensors import safe_open
import torch
from transformers import MistralConfig, MistralModel
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.mistral_spec import SHARDS
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_cuda_mask

GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
ACT = "f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5"


@torch.inference_mode()
def replay(root):
    source = root/"anchor-allocate.LRK8uR/assets"
    reg = root/"mistral-refinement-regret-v1"
    ref = reg/"pair-stripe.QIsoyn/act/result.json"
    if sha256_file(ref) != ACT or os.environ.get("CUDA_VISIBLE_DEVICES") != GPU:
        raise ValueError("incorrect source teacher or visible GPU")
    receipt = json.loads(ref.read_bytes())
    data = (reg/"block-fit-inputs.i64").read_bytes()
    if sha256(data).hexdigest() != receipt["inputs"] or sha256_file(source/"config.json") != receipt["config"]:
        raise ValueError("different historical inputs or config")
    ids = np.frombuffer(data, "<i8").reshape(32, 64).copy()
    cg = cgroup(4)
    verify_cuda_mask(GPU)
    idle = check_idle(GPU)
    torch.cuda.set_per_process_memory_fraction((18<<30)/torch.cuda.get_device_properties(0).total_memory)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    with ExitStack() as stack:
        cfg = MistralConfig.from_pretrained(source, local_files_only=True)
        cfg._attn_implementation = "eager"
        with torch.device("meta"):
            net = MistralModel(cfg)
        need = set(dict(net.named_parameters()))
        copied = set()
        for name, (n, pin) in SHARDS.items():
            path = source/name
            if path.stat().st_size != n or sha256_file(path) != pin:
                raise ValueError("wrong BF16 shard")
            shard = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            for key in shard.keys():
                if key == "lm_head.weight":  # No logits needed for MLP input hooks.
                    continue
                k = key.removeprefix("model.")
                if k in copied or k not in need:
                    raise ValueError("unexpected original parameter")
                mod, field = k.rsplit(".", 1)
                owner = net.get_submodule(mod)
                v = shard.get_tensor(key)
                if v.dtype != torch.bfloat16 or getattr(owner, field).shape != v.shape:
                    raise ValueError("changed BF16 layout")
                setattr(owner, field, torch.nn.Parameter(v.cuda(), requires_grad=False))
                copied.add(k)
        if copied != need or len(net.layers) != 32:
            raise ValueError("incomplete capture graph")
        net.rotary_emb = MistralRotaryEmbedding(cfg, device="cuda")
        net.eval()
        pins = []
        def hook(layer):
            def record(module, inputs):
                x, = inputs
                if len(pins) != layer or x.shape != (32, 64, 4096) or x.dtype != torch.bfloat16:
                    raise ValueError("unexpected source-layer invocation")
                pins.append(sha256(x.contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
            return record
        for i, block in enumerate(net.layers):
            stack.callback(block.mlp.register_forward_pre_hook(hook(i)).remove)
        net(input_ids=torch.from_numpy(ids).cuda(), use_cache=False)
    if len(pins) != 32 or len(receipt["acts"]) != 32:
        raise ValueError("incomplete capture evidence")
    matches = [a == b for a, b in zip(pins, receipt["acts"], strict=True)]
    return dict(old=ACT, inputs=receipt["inputs"], shards=SHARDS, captures=pins, matches=matches,
                passed=all(matches), host_peak=int((cg/"memory.peak").read_text()),
                gpu_peak=torch.cuda.max_memory_reserved(), gpu=GPU, idle=idle,
                torch=str(torch.__version__), cuda=torch.version.cuda, config=receipt["config"],
                scope=cg.name, shape=[32, 64, 4096], scored=False, fresh_documents_accessed=0)


if __name__ == "__main__":
    with gpu_lock(GPU):
        result = replay(Path(sys.argv[1]).resolve(strict=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
