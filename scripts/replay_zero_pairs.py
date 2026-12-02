"""Reproduce the frozen GPU 0 workload in the documented, separately mounted scopes.

Run with the pinned WSL interpreter (no -O). We intentionally preserve the
experimental arithmetic. Never run the reader against a mutable or unpinned
manifest, or point a worker at an existing result directory.
"""
import sys

def reader():
    from pathlib import Path as P
    from struct import Struct
    from hashlib import sha256 as H
    import socket, sys, json
    from harpq.mistral_packing import native_checksum
    b = P(sys.argv[1])
    a = sys.argv[2]
    if a not in ('one', 'full', 'base'):
        raise ValueError('unknown reader arm')
    crc = native_checksum(sys.argv[3])
    raw = (b / 'manifest.json').read_bytes()
    assert H(raw).hexdigest() == ('c9311c2d20d1cde9d2d0d366aa78d3210876095274dd8514223e04c70e799b46' if a == 'one' else 'e59e6e89e06a6003deb333a620f3b57fa44dde5c8dfb62c3167746c60f6cd77b')
    m = json.loads(raw)
    idx = (b / 'index.bin').read_bytes()
    rec = Struct(m['record'])
    assert H(idx).hexdigest() == m['files']['index.bin'][1]
    fp = (b / 'base.pack').open('rb', buffering=0)
    ch = b / 'res.pack'
    assert ch.exists() == (a != 'base')
    fc = ch.open('rb', buffering=0) if ch.exists() else None
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(900)
    sock.bind('weights.sock')
    sock.listen(1)
    (c, _) = sock.accept()
    c.settimeout(180)
    rows = []
    for i in range(32):
        assert c.recv(1) == bytes([i])
        masks = []
        lo = []
        hi = []
        tail = []
        for j in range(112):
            (k, cp, cc, h, d, anc) = rec.unpack_from(idx, (112 * i + j) * rec.size)
            k = 1 + k if a == 'one' else k
            assert k in range(4)
            masks.append(k)
            n = k.bit_count()
            p = fp.read((168 - 4 * n) * 2048)
            assert crc(p) == cp and H(p).digest() == h == anc
            if a == 'one':
                lo.append(p[:172032])
                hi.append(p[172032:])
            else:
                st = 0
                for bit in (1, 2):
                    sz = 163840 if k & bit else 172032
                    (hi if k & bit else lo).append(p[st:st + sz])
                    st += sz
            if fc and n:
                t = fc.read(131072 * n)
                assert crc(t) == cc and H(t).digest() == d
                tail.append(t)
            if not n:
                assert cc == 0 and d == H(b'').digest()
        assert len(lo) == len(hi) == 112
        for arr in ([bytes(masks)], lo, hi, tail):
            c.sendall(b''.join(arr))
        rows.append([fp.tell(), fc.tell() if fc else 0, len(tail)])
    assert fp.read(1) == b'' and (not fc or fc.read(1) == b'')
    json.dump(dict(rows=rows, child_visible=bool(fc), mode=a), open('requests.json', 'x'))
    c.close()

def score():
    from zero_pairs_cuda_decode import guarded_execution
    from score_gguf_control import Weights, compact
    from replay_mistral_original_wsl import original_config
    from transformers import MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
    from harpq.mixtral_wsl import check_idle
    from harpq.integrity import sha256_file as H
    from pathlib import Path as P
    import json, torch as t, numpy as np, socket, sys, os
    (L, Q, I) = map(P, sys.argv[1:4])
    a = sys.argv[4]
    if a not in ('q4', 'one', 'full', 'base'):
        raise ValueError('unknown score arm')
    g = os.environ['CUDA_VISIBLE_DEVICES']
    ad = check_idle(g)
    assert H(I) == '420142e0abc4fdba309afab79d8eaef6000a9864701364ac601aab1439278c2f'

    def put(m, n, z):
        m.get_submodule(n).weight = t.nn.Parameter(z, requires_grad=False)

    def recv(n):
        v = f.read(n)
        assert len(v) == n
        return t.frombuffer(bytearray(v), dtype=t.uint8).cuda()
    G = 'mlp.gate_proj'
    U = 'mlp.up_proj'
    with t.inference_mode(), guarded_execution():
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
        for n in ('model.embed_tokens', 'model.norm', 'lm_head'):
            put(net, n, bank.tensor(n + '.weight'))
        norm = m.norm
        m.norm = t.nn.Identity()
        ids = np.fromfile(I, '<i8').reshape(64, 64)
        h = m.embed_tokens(t.from_numpy(ids).cuda())
        if a != 'q4':
            sock = socket.socket(socket.AF_UNIX)
            sock.connect('weights.sock')
            f = sock.makefile('rb')
            # Only deserialize the locally generated decoder artifacts from the measured run.
            pins = {'low': '78ff78628c2a52a524cbcff75cc3323a93160ba61171a2be5a93ff518bf59791',
                    'coarse': '3bfe9e3c1fd499354c5af62ed166813f85388a8af1ef91ae260360d5efa5e722',
                    'complete': 'd077e264eb78fdfd805a9e252f1b91b91209007c88333810d1150a36dea72ac0'}
            for name in ('low', 'coarse' if a == 'base' else 'complete'):
                if H(P('..')/(name + '.pt')) != pins[name]:
                    raise ValueError('unexpected decoder artifact')
            lo = t.jit.load('../low.pt')
            hi = t.jit.load('../' + ('coarse' if a == 'base' else 'complete') + '.pt')
        for i in range(32):
            tag = f'model.layers.{i}.'
            for n in bank.spec:
                if n.startswith(tag):
                    k = n[len(tag):].removesuffix('.weight')
                    if a == 'q4' or k not in (G, U):
                        put(b, k, bank.tensor(n))
            if a != 'q4':
                sock.sendall(bytes([i]))
                ms = recv(112)
                ix = (ms[:, None] & t.tensor([1, 2], device='cuda') != 0).flatten()
                v = lo(recv(112 * 172032))
                p = recv(112 * 163840)
                w = hi(p) if a == 'base' else hi(p, recv(112 * 131072))
                z = t.empty((224, 128, 4096), device='cuda')
                z[ix] = w.reshape(112, 128, 4096)
                z[~ix] = v.reshape(112, 128, 4096)
                put(b, G, z[::2].reshape(-1, 4096))
                put(b, U, z[1::2].reshape(-1, 4096))
                del z, v, w, p
            h = m(inputs_embeds=h, use_cache=False).last_hidden_state
            print(i, flush=True)
        pin = compact(net, norm, h, ids, P(a + '.npz'))
        cg = P('/sys/fs/cgroup') / P('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        json.dump(dict(output=pin, scope=cg.name, gpu=g, idle=ad, host_peak=int((cg / 'memory.peak').read_text()), events=(cg / 'memory.events').read_text(), gpu_peak=t.cuda.max_memory_reserved()), open('result.json', 'x'))
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    command = sys.argv.pop(1)
    if command == 'reader':
        reader()
    elif command == 'score':
        score()
    else:
        raise SystemExit('expected reader or score')
