"""Canonical layout of the non-expert BF16 weights in the native Granite study."""
from hashlib import sha256

CHUNK = 1 << 20


def geometry():
    yield "model.embed_tokens.weight", (49152, 1024)
    for i in range(24):
        for name, shape in (("input_layernorm", (1024,)),
                            ("self_attn.q_proj", (1024, 1024)), ("self_attn.k_proj", (512, 1024)),
                            ("self_attn.v_proj", (512, 1024)), ("self_attn.o_proj", (1024, 1024)),
                            ("post_attention_layernorm", (1024,)),
                            ("block_sparse_moe.router.layer", (32, 1024))):
            yield f"model.layers.{i}.{name}.weight", shape
    yield "model.norm.weight", (1024,)


def bank_chunks(tensors, out, chunk=CHUNK):
    """Pad only the last page and seal each device-upload chunk."""
    pending = bytearray()
    pins = []
    for tensor in tensors:
        data = memoryview(tensor)
        while data:
            take = min(len(data), chunk - len(pending))
            pending.extend(data[:take])
            data = data[take:]
            if len(pending) == chunk:
                out.write(pending)
                pins.append(sha256(pending).digest())
                pending.clear()
    if pending:
        pending.extend(bytes(-len(pending) % 4096))
        out.write(pending)
        pins.append(sha256(pending).digest())
    return pins
