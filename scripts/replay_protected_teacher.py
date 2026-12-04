"""BF16 MLP input capture; default CLI only replays the historical 32×64 witness."""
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


def historical(root):
    reg = root/"mistral-refinement-regret-v1"
    ref = reg/"pair-stripe.QIsoyn/act/result.json"
    if sha256_file(ref) != ACT:
        raise ValueError("incorrect source teacher")
    receipt = json.loads(ref.read_bytes())
    data = (reg/"block-fit-inputs.i64").read_bytes()
    if sha256(data).hexdigest() != receipt["inputs"]:
        raise ValueError("different historical inputs")
    return receipt, np.frombuffer(data, "<i8").reshape(32, 64).copy()


@torch.inference_mode()
def capture(root, ids, out=None, gpu=GPU):
    source = root/"anchor-allocate.LRK8uR/assets"
    config_pin = "cf25cdf4719f181d1d1d371973285d9afe9afde0d0c6a6fd48de857555ce1e0d"
    if (ids.dtype != np.dtype("<i8") or ids.shape not in ((16, 64), (32, 64))
            or ids.min() < 0 or ids.max() >= 32000 or sha256_file(source/"config.json") != config_pin
            or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu):
        raise ValueError("invalid capture inputs, config or visible GPU")
    documents = len(ids)
    # Documents do not attend to other batch elements. Preserve the old GPU math
    # geometry using independent dummy contexts; neither save nor score those rows.
    padded = np.zeros((32, 64), dtype="<i8")
    padded[:documents] = ids
    cg = cgroup(4)
    verify_cuda_mask(gpu)
    idle = check_idle(gpu)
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
        for name, (shard_bytes, pin) in SHARDS.items():
            path = source/name
            if path.stat().st_size != shard_bytes or sha256_file(path) != pin:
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
                data = x[:documents].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                if len(data) != documents*64*4096*2:
                    raise ValueError("unexpected BF16 prefix length")
                if out is not None:
                    with (out / f"{layer:02}.bf16").open("xb") as f:
                        f.write(data)
                pins.append(sha256(data).hexdigest())
            return record
        for i, block in enumerate(net.layers):
            stack.callback(block.mlp.register_forward_pre_hook(hook(i)).remove)
        net(input_ids=torch.from_numpy(padded).cuda(), use_cache=False)
    if len(pins) != 32:
        raise ValueError("incomplete capture evidence")
    return dict(shards=SHARDS, captures=pins, host_peak=int((cg/"memory.peak").read_text()),
                gpu_peak=torch.cuda.max_memory_reserved(), gpu=gpu, idle=idle,
                torch=str(torch.__version__), cuda=torch.version.cuda, config=config_pin,
                scope=cg.name, shape=[documents, 64, 4096], scored=False)


def replay(root):
    receipt, ids = historical(root)
    result = capture(root, ids)
    matches = [a == b for a, b in zip(result["captures"], receipt["acts"], strict=True)]
    return dict(result, old=ACT, inputs=receipt["inputs"], matches=matches,
                passed=all(matches), fresh_documents_accessed=0)


if __name__ == "__main__":
    with gpu_lock(GPU):
        result = replay(Path(sys.argv[1]).resolve(strict=True))
    print(json.dumps(result, sort_keys=True, allow_nan=False))
