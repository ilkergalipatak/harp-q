"""Equal-cache Mistral replay. See docs/MISTRAL_EQUAL_CACHE_CLOCK.md."""
import argparse
from hashlib import sha256
import json
import time

import numpy as np
import torch as t

import score_gguf_control as g
from budget_scope import cgroup
from clock_three_bit_decode import Engine, env, request, three, to_gpu
from equal_cache_source import Flat, four, pack
from harpq.equal_cache_clock import BILLS, CAP, MIB, ORDERS, assess, write_receipt
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import check_idle, gpu_lock, verify_admission, verify_cuda_mask
from harpq.protected_lanes import mask
from run_protected_lanes import weights
from score_resident_lane_tail import Resident, SIZES


def write(name, obj):
    write_receipt(env("EQ")/name, obj)


def reference(arm):
    if arm == "twin":
        arm = "resident"
    root, pin = {
        "resident": (env("RT")/"quality", "77323a882a4c1246ca8559fb23d759fa86bd37081d3edfafa2a84ad26eb3f640"),
        "three": (env("S")/"quality", "7fe2985a704f324d1a878b5d8a832f42cf72b406cca11f4bdfc60c3db7a79670"),
        "four": (env("R").parent/"3584", "455d240d751a11254babce01aeba00c4d4bcfbc1f3e0c8004f75bf473017ef26"),
    }[arm]
    assert digest(root/"result.json") == pin
    obj = json.loads((root/"result.json").read_bytes())
    assert obj["inputs"] == g.CAL_INPUT and digest(root/"graph.npz") == obj["output"]
    return root, obj


class Execution(Engine):
    @property
    def disk(self):
        return self

    @property
    def total(self):
        return sum(self.source.bill) if self.arm == "resident" else self.source.total

    @property
    def calls(self):
        if self.arm == "resident":
            return sum(v//(8*s) for v, s in zip(self.source.bill, SIZES, strict=True))
        return self.source.calls

    def __init__(self, arm, *, resident_factory=Resident):
        self.arm, self.common, self.visits, self.pending = arm, {}, [], None
        self.w = t.empty((2, 14336, 4096), device="cuda")
        t.cuda.synchronize()
        start = time.perf_counter_ns()
        if arm == "resident":
            self.source = resident_factory(meter_each_read=False)
            self.flags = [t.tensor(mask(lanes, 4096), device="cuda") for lanes in self.source.lanes]
            cold_calls = sum(v//(8*s) for v, s in zip(self.source.cold, SIZES, strict=True))
            self.cold = [sum(self.source.cold), cold_calls, self.source.tail.nbytes]
        else:
            self.source = Flat(arm)
            self.cold = [self.total, self.calls, self.source.cache.nbytes]
        t.cuda.synchronize()
        self.fill_ns = time.perf_counter_ns()-start
        assert self.cold == [BILLS[arm][2]*MIB, BILLS[arm][3], CAP]

    def fill(self, i):
        self.visits.append(i)
        for j in range(0, 112, 8):
            row = 112*i+j
            if self.arm == "resident":
                a, m = (to_gpu(self.source.read(k, row)) for k in (0, 1))
                tail = None if i % 2 else self.source.tail[i//2, j:j+8]
                z = weights(a, m, self.flags[i], tail=tail)
            else:
                z = (three if self.arm == "three" else four)(self.source.at(row))
            self.w[:, 128*j:128*(j+8)].copy_(z.reshape(8, 2, 128, 4096).transpose(0, 1).reshape(2, 1024, 4096))


def admit():
    cg = cgroup(4)
    idle = check_idle(g.GPU)
    verify_cuda_mask(g.GPU)
    t.cuda.set_per_process_memory_fraction((16 << 30)/t.cuda.get_device_properties(0).total_memory, 0)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = False
    return cg, idle


def identity(engine_type, *, bills=BILLS, arms=("three", "four", "resident"), extra=None):
    cg, idle = admit()
    checks = {}
    witness = {} if extra is None else extra()
    assert set(arms) == set(bills) and len(arms) == len(bills)
    for arm in arms:
        _, doc = reference("resident" if arm == "paired" else arm)
        e = engine_type(arm)
        if arm == "four":
            hashes = json.loads((env("EQ")/"four.json").read_bytes())["matrices"]
        else:
            hashes = [[doc["tensors"][f"model.layers.{i}.mlp.{role}_proj"][-1]
                       for role in ("gate", "up")] for i in range(32)]
        base, calls = e.total, e.calls
        for i in range(32):
            e.fill(i)
            for k in (0, 1):
                assert sha256(e.w[k].cpu().numpy()).hexdigest() == hashes[i][k]
        checks[arm] = [64, e.total-base, e.calls-calls, *e.cold]
        assert checks[arm][1:3] == [bills[arm][0]*MIB, bills[arm][1]]
        if hasattr(e.source, "close"):
            e.source.close()
        del e
        t.cuda.empty_cache()
    write("identity.json", dict(gpu=g.GPU, scope=cg.name, idle=idle, checks=checks, kernel=engine_type.__name__, **witness))


def validate_identity(engine_type=None):
    path = env("EQ")/"identity.json"
    obj = json.loads(path.read_bytes())
    assert obj["gpu"] == g.GPU and obj["scope"]
    assert obj["checks"] == {a: [64, m*MIB, c, f*MIB, n, CAP] for a, (m, c, f, n) in BILLS.items()}
    key = digest(path)
    if engine_type is not None:
        # Historical WSL runners used separately pinned identity receipts.
        original = {"487f84ea5d70b7515e70ce3d71d95065c4c42ec5a46b221bad203a5430da1e19": "Execution",
                    "70a846b25776a1c0cac51924039a3d5037cc8d58161da5a7c9b4893c63fe5273": "Single"}
        assert obj.get("kernel", original.get(key)) == engine_type.__name__
    return key


def run(arm, block, engine_type, *, bills=BILLS, verify=validate_identity, seal_last=False, common_factory=g.Weights):
    key = verify(engine_type)
    logical = "resident" if arm == "paired" else arm
    root, doc = reference(logical)
    with np.load(root/"graph.npz") as z:
        scores = {k: z[k] for k in ("top", "known", "lz")}
    assert digest(env("I")) == g.CAL_INPUT
    ids = np.fromfile(env("I"), "<i8").reshape(64, 64)
    cg, idle = admit()
    start = time.perf_counter_ns()
    e = engine_type(arm)
    b = common_factory(env("G"), env("L"))
    net, state, order, live = common_graph(e, b, doc)
    rows = []
    for row in (4, 2*block, 2*block+1):
        cold = row == 4
        steps = request(e, net, state, order, ids, scores, logical, row, cold, seal_last=seal_last,
                        expected=(bills[arm][0]*MIB, bills[arm][1]), epoch_ns=start if cold else None)["steps"]
        fields = ("step", "ns", "payload", "guest", "calls", "kv", "lz_err", "target_err")
        rows.append(dict(row=row, cold=cold, first=steps[0].get("first"),
                         steps=[[s[k] for k in fields] for s in steps]))
        if seal_last:
            rows[-1]["seals"] = [s["seal"] for s in steps]
    write(f"{block}.{arm}.json", dict(arm=arm, block=block, rows=rows, fill_ns=e.fill_ns, cold=e.cold,
          common=live, host=int((cg/"memory.peak").read_text()), device=t.cuda.max_memory_reserved(),
          events=(cg/"memory.events").read_text(), scope=cg.name, gpu=g.GPU, idle=idle,
          torch=t.__version__, identity=key))


def common_graph(e, b, doc):
    ix = {n: {"shape": list(v[1])} for n, v in b.spec.items() if not n.endswith(".weight")}
    net, state, order, shared, cfg = g.anchor_skeleton(ix, e)
    live = 0
    for n in sorted(b.spec):
        if n.endswith(("mlp.gate_proj", "mlp.up_proj")):
            continue
        w = b.tensor(n)
        assert b.audit[n] == doc["tensors"][n]
        live += w.nbytes
        if n in shared:
            pre, attr = n.rsplit(".", 1)
            setattr(net.get_submodule(pre), attr, t.nn.Parameter(w, requires_grad=False))
        else:
            e.common[n] = w
    assert len(b.audit) == 227 and live == 13934542848
    net.model.rotary_emb = g.MistralRotaryEmbedding(cfg, device="cuda")
    net.eval()
    return net, state, order, live


def audit():
    key = validate_identity()
    rr = []
    identity_scope = json.loads((env("EQ")/"identity.json").read_bytes())["scope"]
    for b, arms in enumerate(ORDERS):
        for a in arms:
            r = json.loads((env("EQ")/f"{b}.{a}.json").read_bytes())
            assert (r["arm"], r["block"], r["gpu"], r["identity"]) == (a, b, g.GPU, key)
            assert r["scope"] != identity_scope
            verify_admission(g.GPU, r["idle"])
            rr.append(r)
    print(json.dumps(assess(rr), sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--single-pass", action="store_true", help="use a separate EQ directory for this trial")
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ("pack", "identity", "audit"):
        sub.add_parser(cmd)
    rp = sub.add_parser("run")
    rp.add_argument("arm", choices=BILLS)
    rp.add_argument("block", type=int, choices=(0, 1))
    args = p.parse_args()
    if args.cmd == "pack":
        pack()
    elif args.cmd == "audit":
        audit()
    else:
        implementation = Execution
        if args.single_pass:
            from single_pass_expand import engine_type
            implementation = engine_type(Execution)
        with gpu_lock(g.GPU), t.inference_mode(), t.jit.optimized_execution(False):
            identity(implementation) if args.cmd == "identity" else run(args.arm, args.block, implementation)
