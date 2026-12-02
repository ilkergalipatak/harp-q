"""Reproduce the layer-value diagnostic inside the study's isolated WSL scopes.

From the same private arm directory, start a reader and then one GPU scorer:
  serve BANK CRC32C_LIBRARY scan       |  scan GGML_LIBRARY Q4_GGUF DECODER_DIR
  serve BANK CRC32C_LIBRARY verify     |  native GGML_LIBRARY Q4_GGUF

Use distinct output directories with the pinned ../inputs.i64. Never expose
prior logits or the 65th ID to the scorer. These are untimed quality controls.
"""
import sys

def serve():
    from pathlib import Path as P
    from hashlib import sha256
    import sys, json, os, socket, struct
    from harpq.mistral_packing import native_checksum
    b = P(sys.argv[1])
    crc = native_checksum(sys.argv[2])
    ix = (b / 'index.bin').read_bytes()
    assert sha256(ix).hexdigest() == '775070019c47b59676d8d6eb7218499d33211bda6f1dbe306eb140e488721988'
    rec = struct.Struct('<B3xII32s32s32s')
    s = socket.socket(socket.AF_UNIX)
    s.bind('layers.sock')
    s.listen(1)
    s.settimeout(1200)
    for arm in sys.argv[3:]:
        (c, _) = s.accept()
        c.settimeout(300)
        stats = []
        with (b / 'base.pack').open('rb', buffering=0) as bp, (b / 'res.pack').open('rb', buffering=0) as rp, c:
            for i in range(32):
                msg = c.recv(1)
                assert msg in (bytes([i]), bytes([32 + i]))
                paid = msg[0] >= 32
                lo = []
                hi = []
                child = []
                mask = []
                start = i * 112 * 131072
                if paid:
                    rp.seek(start)
                for j in range(112):
                    (k, pc, cc, h, d, anc) = rec.unpack_from(ix, rec.size * (112 * i + j))
                    assert k < 4
                    mask.append(k)
                    n = k.bit_count()
                    p = bp.read((168 - 4 * n) * 2048)
                    assert sha256(p).digest() == anc == h and crc(p) == pc
                    t = 0
                    for bit in (1, 2):
                        extent = 163840 if k & bit else 172032
                        (hi if k & bit else lo).append(p[t:t + extent])
                        t += extent
                    if paid and n:
                        y = rp.read(n * 131072)
                        assert sha256(y).digest() == d and crc(y) == cc
                        child.append(y)
                assert len(lo) == len(hi) == 112
                rr = sum(map(len, child))
                assert rr == int(paid) * 14680064
                for row in ([bytes(mask)], lo, hi, child):
                    c.sendall(b''.join(row))
                stats.append([i, 37617664, rr, len(child)])
        json.dump(stats, open(arm + '.reads', 'x'))
        print(arm, flush=True)

def scan():
    import torch as t, numpy as np, sys, json, socket, os
    from pathlib import Path as P
    from score_gguf_control import Weights
    from replay_mistral_original_wsl import original_config
    from transformers import MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
    from harpq.integrity import sha256_file as H
    from harpq.mixtral_wsl import check_idle
    (L, Q, D) = map(P, sys.argv[1:4])
    arm = 'scan'
    ad = check_idle(os.environ['CUDA_VISIBLE_DEVICES'])
    I = P('../inputs.i64')
    assert H(I) == '466475aea08ca4e8cacfa0fda8a0d444eed98d33b2ddc26b2ca3eafe5cc1e737'

    def put(m, k, x):
        m.get_submodule(k).weight = t.nn.Parameter(x, requires_grad=False)

    def get(n):
        y = f.read(n)
        assert len(y) == n
        return t.frombuffer(bytearray(y), dtype=t.uint8).cuda()

    def install(upper):
        z = t.empty((224, 128, 4096), device='cuda')
        z[ix] = upper.reshape(-1, 128, 4096)
        z[~ix] = low.reshape(-1, 128, 4096)
        for (v, k) in enumerate(['gate', 'up']):
            put(b, 'mlp.' + k + '_proj', z[v::2].reshape(-1, 4096))

    def forward(x):
        return m(inputs_embeds=x, use_cache=False).last_hidden_state
    with t.inference_mode(), t.jit.optimized_execution(False):
        t.use_deterministic_algorithms(True)
        t.backends.cuda.matmul.allow_tf32 = False
        cfg = original_config()
        with t.device('meta'):
            net = MistralForCausalLM(cfg)
        net.eval()
        m = net.model
        b = m.layers[0]
        m.layers = t.nn.ModuleList([b])
        cfg.num_hidden_layers = 1
        m.rotary_emb = MistralRotaryEmbedding(cfg, device='cuda')
        bank = Weights(Q, L)
        ids = t.from_numpy(np.fromfile(I, '<i8').reshape(64, 64)).cuda()
        for n in ('model.embed_tokens', 'model.norm', 'lm_head'):
            put(net, n, bank.tensor(n + '.weight'))
        norm = m.norm
        m.norm = t.nn.Identity()
        h = {'base': m.embed_tokens(ids)}
        h['full'] = h['base']
        pins = ('78ff78628c2a52a524cbcff75cc3323a93160ba61171a2be5a93ff518bf59791', '3bfe9e3c1fd499354c5af62ed166813f85388a8af1ef91ae260360d5efa5e722', 'd077e264eb78fdfd805a9e252f1b91b91209007c88333810d1150a36dea72ac0')
        assert [H(D / (k + '.pt')) for k in ('low', 'coarse', 'complete')] == list(pins)
        dec = [t.jit.load(str(D / (k + '.pt'))) for k in ('low', 'coarse', 'complete')]
        s = socket.socket(socket.AF_UNIX)
        s.connect('layers.sock')
        f = s.makefile('rb')
        for i in range(32):
            tag = f'model.layers.{i}.'
            for n in bank.spec:
                if n.startswith(tag) and (not n.endswith(('mlp.gate_proj', 'mlp.up_proj'))):
                    put(b, n[len(tag):].removesuffix('.weight'), bank.tensor(n))
            s.sendall(bytes([i + 32]))
            mk = get(112)
            ix = (mk[:, None] & t.tensor([1, 2], device='cuda') != 0).flatten()
            low = dec[0](get(19267584))
            p = get(18350080)
            w = dec[2](p, get(14680064))
            prev = h['base']
            install(dec[1](p))
            for k in list(h):
                if k != 'full':
                    h[k] = forward(h[k])
            install(w)
            h[i] = forward(prev)
            h['full'] = forward(h['full'])
            print(i, flush=True)
        rows = []
        for x in h.values():
            row = []
            for j in range(0, 64, 2):
                y = net.lm_head(norm(x[j:j + 2]))[:, 16:63].double()
                loss = y.logsumexp(-1) - y.gather(-1, ids[j:j + 2, 17:64, None]).squeeze(-1)
                row.extend(loss.mean(1).tolist())
            rows.append(row)
        a = np.array(rows)
        assert np.isfinite(a).all()
        np.save(arm + '.fit.npy', a[:, ::2])
        np.save(arm + '.held.npy', a[:, 1::2])
        cg = P('/sys/fs/cgroup') / P('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        json.dump(dict(arms=list(h), idle=ad, scope=cg.name, gpu=os.environ['CUDA_VISIBLE_DEVICES'], host_peak=int((cg / 'memory.peak').read_text()), gpu_peak=t.cuda.max_memory_reserved(), events=(cg / 'memory.events').read_text()), open(arm + '.json', 'x'))

def native():
    import torch as t, numpy as np, socket, json, sys, ctypes as C
    from pathlib import Path as P
    from score_gguf_control import Weights
    from replay_mistral_original_wsl import original_config
    from transformers import MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
    from harpq.integrity import sha256_file as H
    from harpq.mixtral_wsl import check_idle
    import os
    (L, Q) = map(P, sys.argv[1:3])
    g = os.environ['CUDA_VISIBLE_DEVICES']
    ad = check_idle(g)

    def put(m, k, z):
        m.get_submodule(k).weight = t.nn.Parameter(z, requires_grad=False)
    lib = C.CDLL(str(L))

    def native(x, k):
        x = np.ascontiguousarray(x)
        out = np.empty((14336, 4096), 'f4')
        fn = getattr(lib, 'dequantize_row_q%d_K' % k)
        fn.argtypes = [C.c_void_p, C.c_void_p, C.c_int64]
        fn.restype = None
        fn(x.ctypes.data, out.ctypes.data, out.size)
        return t.from_numpy(out).cuda()

    def digits(a):
        a = a.reshape(-1, 64)
        v = np.empty((len(a), 128), 'u1')
        v[:, ::2] = a & 51
        v[:, 1::2] = a >> 2 & 51
        return v

    def get(n):
        y = f.read(n)
        assert len(y) == n
        return np.frombuffer(y, 'u1')
    with t.inference_mode():
        t.use_deterministic_algorithms(True)
        t.backends.cuda.matmul.allow_tf32 = False
        cfg = original_config()
        with t.device('meta'):
            net = MistralForCausalLM(cfg)
        net.eval()
        m = net.model
        b = m.layers[0]
        m.layers = t.nn.ModuleList([b])
        cfg.num_hidden_layers = 1
        m.rotary_emb = MistralRotaryEmbedding(cfg, device='cuda')
        bank = Weights(Q, L)
        I = P('../inputs.i64')
        assert H(I) == '466475aea08ca4e8cacfa0fda8a0d444eed98d33b2ddc26b2ca3eafe5cc1e737'
        ids = np.fromfile(I, '<i8').reshape(64, 64)
        for k in ('model.embed_tokens', 'model.norm', 'lm_head'):
            put(net, k, bank.tensor(k + '.weight'))
        norm = m.norm
        m.norm = t.nn.Identity()
        ys = [m.embed_tokens(t.from_numpy(ids).cuda())] * 3
        s = socket.socket(socket.AF_UNIX)
        s.connect('layers.sock')
        f = s.makefile('rb')
        for i in range(32):
            for n in bank.spec:
                tag = f'model.layers.{i}.'
                k = n[len(tag):].removesuffix('.weight')
                if n.startswith(tag) and k not in ('mlp.gate_proj', 'mlp.up_proj'):
                    put(b, k, bank.tensor(n))
            s.sendall(bytes([32 + i]))
            mask = get(112)
            sel = (mask[:, None] & [1, 2] > 0).ravel()
            ix = np.where(sel, 112 + np.cumsum(sel) - 1, np.cumsum(~sel) - 1)
            lo = native(get(19267584), 2)
            hi = get(18350080).reshape(112, -1)
            meta = hi[:, :32768].reshape(-1, 16)
            z = digits(hi[:, 32768:]) << 2
            tail = digits(get(14680064))
            for full in [False, True]:
                high = native(np.column_stack((meta, z | (tail if full else 17))), 4)
                a = t.cat((lo, high)).reshape(224, 128, 4096)
                for (j, k) in enumerate(('gate', 'up')):
                    put(b, 'mlp.' + k + '_proj', a[t.from_numpy(ix[j::2].copy()).cuda()].reshape(14336, 4096))
                for j in range(3):
                    if full == (j == 1 or (j == 2 and i == 7)):
                        ys[j] = m(inputs_embeds=ys[j], use_cache=False).last_hidden_state
            print(i, flush=True)
        rows = []
        for y in ys:
            row = []
            for j in range(0, 64, 2):
                x = net.lm_head(norm(y[j:j + 2])).cpu().numpy()[:, 16:63].astype('f8')
                mx = x.max(-1)
                lz = mx + np.log(np.exp(x - mx[:, :, None]).sum(-1))
                row.extend((lz - np.take_along_axis(x, ids[j:j + 2, 17:64, None], -1)[:, :, 0]).mean(1))
            rows.append(row)
        np.save('native.npy', rows)
        cg = P('/sys/fs/cgroup') / P('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        json.dump(dict(gpu=g, idle=ad, scope=cg.name, host_peak=int((cg / 'memory.peak').read_text()), events=(cg / 'memory.events').read_text()), open('native.json', 'x'))
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('verification assertions required')
    entry = {'serve': serve, 'scan': scan, 'native': native}
    entry[sys.argv.pop(1)]()
