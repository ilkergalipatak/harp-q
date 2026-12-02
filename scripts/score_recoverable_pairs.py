"""Frozen GPU-0 fit and scoring entry points for the private HQRPAIR1 trial.

Run only within the study's separate input-only mounts, idle GPU lock, and
no-swap cgroup. Arguments (paths are local to WSL):
  fit BANK OLD_BF16_ACTS FRACTION_PT OUTPUT
  score GGML_LIB Q4_GGUF INPUTS_I64 FRACTION_PT CENTERS_F32 FIT_DIR ARM
The scorer expects a reader on weights.sock in its fresh working directory
for every arm except q4. The temporary dense projections are quality-oracle
workspace, not the cold-start or warm memory of a single-token server.
"""
import sys

def fit():
    from pathlib import Path as P
    import os, sys, json, numpy as np, torch as t
    from harpq.integrity import sha256_file as H
    from harpq.mixtral_wsl import check_idle
    (B, A, J, out) = map(P, sys.argv[1:])
    meta = B / 'manifest.json'
    assert H(meta) == '142c258be1685566ad3aec91564512a775f212a294cfee865819b2d749e7eb3c'
    bank = json.load(open(meta))
    assert all((H(B / n) == v[1] for (n, v) in bank['files'].items()))
    assert H(A / 'result.json') == 'f235e3419fcbac1da8f0a4113c232875a8ab4ca9a9d5f5e304c5e7c1e3fa7ca5'
    ar = json.load(open(A / 'result.json'))
    assert H(J) == 'fa417ab0cff9a5d5ad72f2e8f64e7c35dd18716d9918d5a6452439174f3a23ad'
    g = os.environ['CUDA_VISIBLE_DEVICES']
    ad = check_idle(g)
    cu = lambda a: t.from_numpy(a.copy()).cuda()
    with t.inference_mode(), t.jit.optimized_execution(False):
        t.use_deterministic_algorithms(True)
        t.backends.cuda.matmul.allow_tf32 = False
        dec = t.jit.load(str(J))
        cent = np.fromfile(B / 'centers.f32', '<f4').reshape(32, 2, 4)
        for part in [0, 1]:
            grid = []
            with (B / 'base.pack').open('rb') as bp, (B / 'res.pack').open('rb') as cp:
                for i in range(32):
                    act = A / f'{i:02}.bf16'
                    assert H(act) == ar['acts'][i]
                    x = cu(np.fromfile(act, '<u2').reshape(2, 1024, 4096)[part]).view(t.bfloat16).float()
                    err = []
                    mu = cu(np.tile(cent[i], (8, 1)))
                    for j in range(14):
                        p = cu(np.fromfile(bp, 'u1', 8 * 327680))
                        c = cu(np.fromfile(cp, 'u1', 8 * 262144))
                        a = []
                        for paid in (False, True):
                            w = dec(p, c, mu, t.full((16,), paid, device='cuda')).reshape(8, 2, 128, 4096)
                            (gw, uw) = [w[:, r].reshape(-1, 4096) for r in (0, 1)]
                            a.append(t.nn.functional.silu(x @ gw.T) * (x @ uw.T))
                        err.extend(((a[0] - a[1]).double().reshape(1024, 8, 128) ** 2).sum((0, 2)).tolist())
                    grid.append(err)
            z = np.array(grid)
            assert z.shape == (32, 112) and np.isfinite(z).all()
            np.save(out / ('held.npy' if part else 'train.npy'), z)
            if part == 0:
                fit = np.zeros((32, 112), 'u1')
                stride = fit.copy()
                for i in range(32):
                    n = 59 + i % 2
                    fit[i, np.argsort(-z[i], kind='stable')[:n]] = 1
                    stride[i, np.arange(n) * 112 // n] = 1
                for (tag, v) in [('fitted', fit), ('shift', np.roll(fit, 56, axis=1)), ('stride', stride)]:
                    (out / (tag + '.bits')).write_bytes(np.packbits(v, axis=1, bitorder='little').tobytes())
                print('frozen', H(out / 'fitted.bits'), flush=True)
            else:
                print('held unpaid SSE', *[round(float(z[~v.astype(bool)].sum()), 3) for v in (fit, stride, np.roll(fit, 56, axis=1))], flush=True)
        cg = P('/sys/fs/cgroup') / P('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        json.dump(dict(gpu=g, idle=ad, scope=cg.name, host_peak=int((cg / 'memory.peak').read_text()), events=(cg / 'memory.events').read_text()), open(out / 'receipt.json', 'x'))

def score():
    import torch as t, numpy as np, json, os, sys, socket, hashlib
    from pathlib import Path as P
    from score_gguf_control import Weights, compact
    from replay_mistral_original_wsl import original_config
    from transformers import MistralForCausalLM
    from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding
    from harpq.integrity import sha256_file as H
    from harpq.lazy_experts import bound_bytes
    from harpq.mixtral_wsl import check_idle
    from harpq.recoverable_pairs import checked_plan
    (L, Q, I, J, U, F) = map(P, sys.argv[1:7])
    a = sys.argv[7]
    g = os.environ['CUDA_VISIBLE_DEVICES']
    ad = check_idle(g)
    pilot_input = '466475aea08ca4e8cacfa0fda8a0d444eed98d33b2ddc26b2ca3eafe5cc1e737'
    confirmation = {
        'inputs0.i64':'519a38e7d4b59a49410f1fc8a11db3d60206555cdf243f20acfd5dcfc0fdb149',
        'inputs1.i64':'d30ba2c624044b99ae1b6aa81cd2f9b14bc863ed68b775d347b81aba3188b12e',
        'inputs2.i64':'1f6486c97f658181a1e75abcc841707cf8f49d8260734a1c137b2285e3010531',
        'inputs3.i64':'fdfb5dd50a2a0473372e32dbd0812fd0fbb50e1641226a469e56f3240e567f36'}
    assert H(I) == (confirmation.get(I.name,pilot_input) if a=='stride' else pilot_input)
    assert H(J) == 'fa417ab0cff9a5d5ad72f2e8f64e7c35dd18716d9918d5a6452439174f3a23ad'

    def put(m, k, z):
        m.get_submodule(k).weight = t.nn.Parameter(z, requires_grad=False)

    def recv(n):
        z = f.read(n)
        assert len(z) == n
        return t.frombuffer(bytearray(z), dtype=t.uint8).cuda()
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
        source = Weights(Q, L)
        ids = np.fromfile(I, '<i8').reshape(64, 64)
        for k in ('model.embed_tokens', 'model.norm', 'lm_head'):
            put(net, k, source.tensor(k + '.weight'))
        norm = m.norm
        m.norm = t.nn.Identity()
        h = m.embed_tokens(t.from_numpy(ids).cuda())
        separate = a in ('rolefull','up','gate','checker','paired')
        shape = (32,112,2) if separate else (32,112)
        mask = np.full(shape, a in ('full','rolefull'))
        if a != 'q4':
            dec = t.jit.load(str(J))
            center_pin = '90de933ae1d582d817e5827421271bcba00493383539b7d42dcd194e5f4e2102'
            mu = np.frombuffer(bound_bytes(U,center_pin,1024), '<f4').reshape(32, 2, 4).copy()
            if a == 'mid':
                mu[:] = 1.5
            if a not in ('full', 'base', 'rolefull'):
                name = 'fitted' if a == 'mid' else a
                raw = checked_plan(name,(F / (name + '.bits')).read_bytes())
                mask = np.unpackbits(np.frombuffer(raw,'u1'),bitorder='little').reshape(shape).astype(bool)
            s = socket.socket(socket.AF_UNIX)
            s.connect('weights.sock')
            f = s.makefile('rb')
        for i in range(32):
            tag = f'model.layers.{i}.'
            for n in source.spec:
                if n.startswith(tag):
                    k = n[len(tag):].removesuffix('.weight')
                    if a == 'q4' or k not in ('mlp.gate_proj', 'mlp.up_proj'):
                        put(b, k, source.tensor(n))
            if a != 'q4':
                flags = mask[i]
                s.sendall(bytes([i]) + np.packbits(flags, bitorder='little').tobytes())
                p = recv(112 * 327680).reshape(112, 2, -1)
                c = t.zeros((112, 2, 131072), dtype=t.uint8, device='cuda')
                role_flags = flags if separate else np.repeat(flags[:,None],2,axis=1)
                sel = t.from_numpy(role_flags.copy()).cuda()
                if role_flags.any():
                    c[sel] = recv(int(role_flags.sum())*131072).reshape(-1,131072)
                u = t.from_numpy(np.tile(mu[i], (8, 1))).cuda()
                w = t.cat([dec(p[z:z+8], c[z:z+8], u, sel[z:z+8].reshape(-1))
                           for z in range(0,112,8)]).reshape(112,2,128,4096)
                for (j, k) in enumerate(('gate', 'up')):
                    put(b, 'mlp.' + k + '_proj', w[:, j].reshape(-1, 4096))
                del p, c, w
            h = m(inputs_embeds=h, use_cache=False).last_hidden_state
            print(i, flush=True)
        pin = compact(net, norm, h, ids, P('scores.npz'))
        raw = hashlib.sha256()
        for z in range(0, 64, 2):
            raw.update(net.lm_head(norm(h[z:z + 2])).cpu().numpy().tobytes())
        cg = P('/sys/fs/cgroup') / P('/proc/self/cgroup').read_text().strip().split(':')[-1].lstrip('/')
        json.dump(dict(scores=pin, raw=raw.hexdigest(), slots=int(mask.sum()), scope=cg.name, idle=ad, gpu=g, gpu_peak=t.cuda.max_memory_reserved(), host_peak=int((cg / 'memory.peak').read_text()), events=(cg / 'memory.events').read_text()), open('score.json', 'x'))
if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('verification assertions required')
    {'fit': fit, 'score': score}[sys.argv.pop(1)]()
