"""Four-way full-graph WSL study. See docs/MISTRAL_PAIRED_EXTENT_CLOCK.md."""
import argparse
import json

import torch

import clock_equal_cache as clock
from harpq.equal_cache_clock import CAP, MIB, PAIR_BILLS, PAIR_ORDERS, assess_paired
from harpq.integrity import sha256_file as digest
from harpq.mixtral_wsl import gpu_lock, verify_admission
from paired_extent_source import PACK, PairedSource, pack
from score_resident_lane_tail import Resident
from single_pass_expand import engine_type


class Compared(clock.Execution):
    def __init__(self, arm):
        self.paired = arm == "paired"
        super().__init__("resident" if self.paired else arm,
                         resident_factory=PairedSource if self.paired else Resident)

    @property
    def total(self):
        return self.source.total if self.paired else super().total

    @property
    def calls(self):
        return self.source.calls if self.paired else super().calls


Single = engine_type(Compared)


def witness():
    assert digest(clock.env("EQ")/"coupled.pack") == PACK
    source = PairedSource(admit=False)
    try:
        parent = source.base(3576)
        assert source.calls == 1 and len(parent) == source.total == 8*327680
        for stage in (1, 2):
            try:
                source.read(stage, 3576)
            except ValueError:
                pass
            else:
                raise AssertionError("orphan stage accepted")
        assert source.calls == 1 and source.bill == [len(parent), 0, 0] and source.cursor.pending is None
        return dict(pack=PACK, orphan_rejections=2, base=[len(parent), 1, [1, 0, 0]])
    finally:
        source.close()


def validate(_engine=None):
    path = clock.env("EQ")/"identity.json"
    obj = json.loads(path.read_bytes())
    assert obj["gpu"] == clock.g.GPU and obj["pack"] == PACK and obj["scope"]
    assert obj["orphan_rejections"] == 2 and obj["base"] == [8*327680, 1, [1, 0, 0]]
    assert obj["checks"] == {a:[64, m*MIB, c, f*MIB, fc, CAP] for a,(m,c,f,fc) in PAIR_BILLS.items()}
    verify_admission(clock.g.GPU, obj["idle"])
    return digest(path)


def audit():
    key = validate()
    root = clock.env("EQ")
    probe = json.loads((root/"identity.json").read_bytes())
    rows = []
    for b, arms in enumerate(PAIR_ORDERS):
        for arm in arms:
            r = json.loads((root/f"{b}.{arm}.json").read_bytes())
            assert (r["block"],r["arm"],r["identity"],r["gpu"]) == (b,arm,key,clock.g.GPU)
            assert r["scope"] != probe["scope"]
            verify_admission(clock.g.GPU, r["idle"])
            rows.append(r)
    print(json.dumps(assess_paired(rows), sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("evidence commands require assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="mode", required=True)
    for mode in ("pack", "identity", "audit"):
        sub.add_parser(mode)
    p = sub.add_parser("run")
    p.add_argument("arm", choices=PAIR_BILLS)
    p.add_argument("block", type=int, choices=(0, 1))
    args = ap.parse_args()
    if args.mode == "pack":
        pack()
    elif args.mode == "audit":
        audit()
    else:
        with gpu_lock(clock.g.GPU), torch.inference_mode(), torch.jit.optimized_execution(False):
            if args.mode == "identity":
                clock.identity(Single, bills=PAIR_BILLS, arms=("paired","resident","three","four"), extra=witness)
            else:
                clock.run(args.arm, args.block, Single, bills=PAIR_BILLS, verify=validate, seal_last=True)
