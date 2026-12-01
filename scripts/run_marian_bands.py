"""One offline, single-GPU Marian arm. References and packed weights use separate mounts."""
import argparse
import json
import os
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from transformers import MarianConfig, MarianMTModel

from budget_scope import cgroup
from harpq.integrity import sha256_file
from harpq.marian_bands import StageBands
from harpq.marian_assets import REVISION
from prepare_marian_bands import save

GPU = "GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8"
ARMS = ("cal", "fp32", "w4", "oracle", "dynamic", "static", "full", "missing")


def checked(path, pin):
    if sha256_file(path) != pin:
        raise ValueError(f"wrong artifact: {path.name}")
    return path


def energy_band(x):
    return int(x.reshape(8, 256).double().square().sum(1).argmax())


def unpack_delta(codes,scales):
    digits=((codes[:,None] >> torch.arange(0,8,2,device=codes.device,dtype=torch.uint8)) & 3).to(torch.int8)
    ds=torch.where(digits>=2,digits-4,digits).view(256,512)
    return scales*ds*0.25


class Projection(torch.nn.Module):
    expand_selected = staticmethod(unpack_delta)

    def __init__(self, a, i, bias, seal, fixed):
        super().__init__()
        self.i, self.arm, self.rows, self.fixed = i, a.arm, [], fixed
        self.bias = bias
        self.reader = None
        def get(tag):
            key = f"{tag}-{i}.npy"
            return torch.from_numpy(np.load(checked(a.weights/key, seal["oracle"][key]), allow_pickle=False))
        if a.arm in ("cal", "w4", "oracle", "fp32"):
            self.register_buffer("base", get("original" if a.arm == "fp32" else "w4"))
            if a.arm == "oracle":
                self.register_buffer("high", get("w6"))
        else:
            self.reader = StageBands(a.weights, i, seal["frames"][i])
            self.register_buffer("base", torch.from_numpy(self.reader.base.T.copy()))
            self.register_buffer("scales", torch.from_numpy(self.reader.signed_scale))
            # Keep only sealed digests on the reader once tensors move to GPU.
            del self.reader.base, self.reader.signed_scale

    def get_codes(self, band, device):
        payload,extents=self.reader.fetch(band)
        if payload is None:return None,[]
        return torch.from_numpy(np.frombuffer(payload,"u1").copy()).to(device),extents

    def forward(self, x):
        if tuple(x.shape) != (1, 1, 2048) or not x.is_cuda:
            raise ValueError("expected one GPU decoder token")
        # A physical static comparator knows the calibrated band without a GPU
        # energy scan or a host synchronization. Keep legacy trace arms intact.
        band = self.fixed if self.arm=="fixed-code-cache" else energy_band(x)
        chosen = self.fixed if self.arm == "static" else band
        sl = slice(chosen*256, (chosen+1)*256)
        traces = []
        if self.arm == "oracle":
            mixed = self.base.clone()
            mixed[:, sl] = self.high[:, sl]
            result = F.linear(x, mixed, self.bias)
        else:
            result = F.linear(x, self.base, self.bias)
            if self.reader is not None:
                for b in range(8) if self.arm == "full" else (chosen,):
                    codes, extents = self.get_codes(b,x.device)
                    if codes is None:
                        continue
                    bs = slice(b*256, (b+1)*256)
                    delta = self.expand_selected(codes,self.scales[bs])
                    result = result + x[..., bs] @ delta
                    traces.extend([off, length, codes.numel()] for off, length in extents)
        self.rows.append([band, chosen, traces])
        return result


@torch.inference_mode()
def run(a):
    cgroup(4)
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != GPU or torch.cuda.device_count() != 1 or
            torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"):
        raise RuntimeError("GPU 0 identity not isolated")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    seal = json.loads(checked(a.core/"seal.json", a.seal).read_bytes())
    if seal["revision"] != REVISION:
        raise ValueError("wrong revision")
    panel = json.loads(checked(a.core/"panel.json", seal["panel"]).read_bytes())
    cfg = MarianConfig.from_json_file(checked(a.core/"config.json", seal["config"]))
    model = MarianMTModel(cfg).eval()
    state = torch.load(checked(a.core/"shared.pt", seal["shared"]), weights_only=True, map_location="cpu")
    missing, extra = model.load_state_dict(state, strict=False)
    if extra or set(missing) != {f"model.decoder.layers.{i}.fc2.weight" for i in range(6)}:
        raise ValueError("shared core must omit exactly the six targeted weights")
    del state
    fixed = [0]*6
    if a.arm == "static":
        cal = json.loads(checked(a.cal, a.cal_pin).read_bytes())
        if (cal["arm"], cal["seal"]) != ("cal", a.seal):
            raise ValueError("wrong calibration")
        fixed = cal["fixed"]
    projs = []
    for i, layer in enumerate(model.model.decoder.layers):
        layer.fc2 = Projection(a, i, layer.fc2.bias, seal, fixed[i])
        projs.append(layer.fc2)
    observed = [[] for p in projs]
    if a.projections:
        def record(module, args, output):
            observed[module.i].append((args[0].view(-1).cpu().numpy(), output.view(-1).cpu().numpy()))
        for proj in projs:
            proj.register_forward_hook(record)
    model.to("cuda")
    ids, all_logits, ends = [], [], []
    for row in panel["cal" if a.arm == "cal" else "test"]:
        src = torch.tensor([row["src"]], device="cuda")
        enc = model.model.encoder(input_ids=src)
        past = None
        token = cfg.decoder_start_token_id
        for target in row["tgt"]:
            o = model(encoder_outputs=enc, decoder_input_ids=torch.tensor([[token]], device="cuda"),
                      past_key_values=past, use_cache=True)
            past, token = o.past_key_values, target
            if past is None:
                raise RuntimeError("decoder KV was not retained")
            ids.append(target)
            all_logits.append(o.logits[0,0].float().cpu().numpy())
        ends.append(len(ids))
    logits = np.stack(all_logits)
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite logit")
    path = a.out/"logits.npy"
    with path.open("xb") as f:
        np.save(f, logits, allow_pickle=False)
    counts = [[z[0] for z in v.rows] for v in projs]
    result = dict(arm=a.arm, seal=a.seal, gpu=GPU, host_cap_gib=4, torch=torch.__version__,
                  ids=ids, ends=ends, rows=[v.rows for v in projs], logits=sha256_file(path),
                  fixed=[int(np.bincount(z,minlength=8).argmax()) for z in counts] if a.arm=="cal" else fixed)
    if a.projections:
        path = a.out/"projections.npz"
        with path.open("xb") as f:
            np.savez(f, x=np.asarray([[x for x,y in layer] for layer in observed]),
                     y=np.asarray([[y for x,y in layer] for layer in observed]),
                     bias=np.stack([p.bias.cpu().numpy() for p in projs]))
        result["projections"] = sha256_file(path)
    save(a.out/"result.json", result)
    print(a.arm, len(ids), sha256_file(a.out/"result.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=ARMS)
    for key in ("core", "weights", "out"):
        p.add_argument(key,type=Path)
    p.add_argument("seal"); p.add_argument("--cal", type=Path); p.add_argument("--cal-pin")
    p.add_argument("--projections", action="store_true")
    run(p.parse_args())
