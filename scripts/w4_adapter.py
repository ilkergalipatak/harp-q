"""B1-only glue around unmodified GPTQ math; never a compressed inference backend."""
import importlib.util
from pathlib import Path
import subprocess
import sys

import torch

from harpq.integrity import sha256_file
from harpq.w4_protocol import UPSTREAM_COMMIT, UPSTREAM_HASHES, GPTQ_SETTINGS

GROUPS = (('self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'),
          ('self_attn.o_proj',), ('mlp.up_proj', 'mlp.gate_proj'), ('mlp.down_proj',))


def load_upstream(root):
    root = Path(root).resolve()
    def git(*args):
        return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()
    if git('rev-parse', 'HEAD') != UPSTREAM_COMMIT or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('GPTQ source revision/cleanliness mismatch')
    for name, digest in UPSTREAM_HASHES.items():
        if sha256_file(root/name) != digest:
            raise ValueError(f'GPTQ source hash mismatch: {name}')
    for name, filename in (('quant', 'quant.py'), ('harpq_original_gptq', 'gptq.py')):
        if name in sys.modules:
            if Path(sys.modules[name].__file__).resolve() != root/filename:
                raise ValueError(f'conflicting loaded upstream module: {name}')
            continue
        spec = importlib.util.spec_from_file_location(name, root/filename)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules['harpq_original_gptq'], dict(commit=UPSTREAM_COMMIT, sha256=UPSTREAM_HASHES)


def check_weights(w):
    if w.device.type != 'cuda' or w.dtype != torch.float16 or w.ndim != 2:
        raise ValueError('B1 requires a CUDA FP16 weight matrix')
    if min(w.shape) < 1 or w.shape[1] % 128 or not torch.isfinite(w).all():
        raise ValueError('invalid B1 weight geometry/values')


@torch.no_grad()
def grid_rtn(w, core):
    check_weights(w)
    result = torch.empty_like(w)
    for start in range(0, w.shape[1], 128):
        original = w[:, start:start+128].float()
        quantizer = core.Quantizer()
        quantizer.configure(4, perchannel=True, sym=False, mse=False)
        quantizer.find_params(original, weight=True)
        result[:, start:start+128] = core.quantize(original, quantizer.scale,
                                                  quantizer.zero, quantizer.maxq).half()
    if not torch.isfinite(result).all():
        raise ValueError('nonfinite upstream grid reconstruction')
    return result


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, tuple):
        return tuple(move(v, device) for v in value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise ValueError(f'unsupported captured layer argument: {type(value)}')


class _CapturedInputs(Exception):
    pass


@torch.no_grad()
def capture_inputs(model, windows):
    """Capture exact Transformers-generated kwargs, including RoPE; never run holdout text."""
    if len(windows.shape) != 2 or min(windows.shape) < 1:
        raise ValueError('nonempty token windows required')
    inputs = []
    def capture(module, args, kwargs):
        if len(args) != 1 or kwargs.get('use_cache') or kwargs.get('past_key_value') is not None:
            raise ValueError('unexpected cache/hidden-state calling convention')
        inputs.append((args[0].detach().cpu(), {k: move(v, 'cpu') for k, v in kwargs.items()}))
        raise _CapturedInputs()
    handle = model.model.layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    try:
        for ids in windows:
            try:
                model(torch.as_tensor(ids[None], dtype=torch.long, device='cuda'), use_cache=False)
            except _CapturedInputs:
                continue
            raise RuntimeError('first decoder layer was not captured')
    finally:
        handle.remove()
    if len(inputs) != len(windows):
        raise ValueError('incomplete calibration capture')
    return inputs


@torch.no_grad()
def replay_block(block, hidden, kwargs):
    result = block(hidden.to('cuda'), **{k: move(v, 'cuda') for k, v in kwargs.items()})[0]
    if not torch.isfinite(result).all():
        raise ValueError('nonfinite block reconstruction')
    return result


@torch.no_grad()
def quantize_block(block, inputs, core):
    """Original true-sequential groups; all inputs within a group see its pre-fit weights."""
    expected = {name for group in GROUPS for name in group}
    actual = {name for name, module in block.named_modules() if isinstance(module, torch.nn.Linear)}
    if actual != expected or not inputs:
        raise ValueError('projection/input coverage mismatch')
    coverage = {}
    for group in GROUPS:
        fitters, handles = {}, []
        try:
            for name in group:
                layer = block.get_submodule(name)
                check_weights(layer.weight)
                if layer.bias is not None:
                    raise ValueError('unexpected projection bias')
                fitter = core.GPTQ(layer)
                fitter.quantizer = core.Quantizer()
                fitter.quantizer.configure(4, perchannel=True, sym=False, mse=False)
                fitters[name] = fitter
                coverage[name] = 0
                def record(module, args, output, name=name, fitter=fitter):
                    if not torch.isfinite(args[0]).all():
                        raise ValueError('nonfinite calibration activation')
                    fitter.add_batch(args[0].detach(), output.detach())
                    coverage[name] += args[0].numel()//module.in_features
                handles.append(layer.register_forward_hook(record))
            for hidden, kwargs in inputs:
                replay_block(block, hidden, kwargs)
            for handle in handles:
                handle.remove()
            for name, fitter in fitters.items():
                if coverage[name] != sum(h.shape[0]*h.shape[1] for h, _ in inputs):
                    raise ValueError('incomplete GPTQ calibration coverage')
                fitter.fasterquant(**{k: GPTQ_SETTINGS[k] for k in
                    ('blocksize', 'percdamp', 'groupsize', 'actorder', 'static_groups')})
                if not torch.isfinite(fitter.layer.weight).all():
                    raise ValueError('nonfinite GPTQ reconstruction')
        finally:
            for handle in handles:
                handle.remove()
            for fitter in fitters.values():
                fitter.free()
    return coverage
