"""G32 isolated calibration, purchase seal and post-seal scoring; never fetch assets."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
try:  # Flat deployment next to the archived GPU workers.
    from reserved_exchange import ExchangeBuyer, calibrate, verify_ledger
    from protected_rate import evaluate
except ModuleNotFoundError:
    from harpq.reserved_exchange import ExchangeBuyer, calibrate, verify_ledger
    from harpq.protected_rate import evaluate

OLD = "5195433eed17e5793eab29e750f1e06436d9070d3eb60b7e7139998936a0c16f"
POWER = "0092c4fcd776ff57f225fc3b7c5920aad4dea5c9fe7c32eb995290df164b4f0d"
ERROR = "e6d7584ef1728019dba9aa80ca20af3c9251ad2d1a92d095c62f312dcb9193ad"
PREVIOUS = "c18190a05f9817fb5f8f0214183fca9a314f212ed141fcb648befc785addcc4b"
CAP = 229462016


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def checked(p, pin):
    raw = p.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"changed {p.name}")
    return raw


def array(p, pin):
    return np.load(BytesIO(checked(p, pin)), allow_pickle=False)


def write_array(p, a):
    with p.open("xb") as f:
        np.save(f, a, allow_pickle=False)
    return digest(p)


def save(p, rec):
    with p.open("x") as f:
        print(json.dumps(rec, sort_keys=True, allow_nan=False), file=f)
    print(digest(p))


def run(w, oldfit, phase, pin=None):
    old = json.loads(checked(oldfit/"fit.json", OLD))["arrays"]
    # Deployment matches repository source basenames; no model paths in rule or score.
    code = {p.name: digest(p) for p in sorted((w/"code").iterdir()) if p.is_file()}
    if phase == "fit":
        historical = w.parent/"qualification.WruHVc/geom/run"
        p, e = array(historical/"power.npy", POWER), array(historical/"error.npy", ERROR)
        if p.shape != (1024,32,14) or e.shape != p.shape:
            raise ValueError("not the old calibration-only half")
        lo, hi = calibrate(p, e)
        save(w/"rule.json", dict(code=code, old=OLD, power=POWER, error=ERROR,
                                  lower=write_array(w/"lower.npy", lo), upper=write_array(w/"upper.npy", hi)))
        return
    panel = json.loads((w/"panel/seal.json").read_bytes())
    rule_pin = panel["rule_sha256"]
    rule = json.loads(checked(w/"rule.json", rule_pin))
    if (panel["previous_panel"] != PREVIOUS or not panel["admitted"] or panel["collisions"]
            or panel["scored"] or rule["code"] != code or rule["old"] != OLD):
        raise ValueError("fresh cohort or frozen code mismatch")
    s = w/"screen"
    policy = json.loads((s/"policy.json").read_bytes())
    if (policy["panel_seal"] != digest(w/"panel/seal.json") or
            policy["capture"] != digest(w/"capture/capture.json") or policy["stage_reads"] != [448,224,0]
            or policy["fit"] != OLD or policy["rehearsal"] or not policy["admitted"]):
        raise ValueError("different low-stage source")
    energy = array(s/"power.npy", policy["power"])
    legacy = array(s/"mask.npy", policy["mask"])
    fixed, price = (array(oldfit/(k+".npy"), old[k]) for k in ("fixed","price"))
    if (energy.shape != (1024,32,14) or legacy.shape != energy.shape or legacy.dtype != bool
            or fixed.shape != (32,14) or fixed.dtype != bool or price.shape != fixed.shape
            or not (price[::2] == 987136).all() or not (price[1::2] == 1101824).all()):
        raise ValueError("wrong panel or tariff geometry")
    binding = dict(rule=rule_pin, panel=policy["panel_seal"], policy=digest(s/"policy.json"))
    if phase == "buy":
        if (s/"error.json").exists() or (s/"error.npy").exists():
            raise ValueError("cannot buy after endpoint measurements")
        buyer = ExchangeBuyer(array(w/"lower.npy", rule["lower"]), array(w/"upper.npy", rule["upper"]), fixed, 1024)
        mask = np.stack([buyer.commit(i, energy[:, i]) for i in range(32)], axis=1)
        verify_ledger(fixed, mask, buyer.debits)
        hybrid = legacy.copy()
        hybrid[:,::2] = fixed[::2]
        for m in (mask, hybrid, fixed[None]):
            if (not ((m*price).sum((1,2)) == CAP).all() or
                    any(not (m[:,p::2].sum((1,2)) == q).all() for p,q in enumerate((84,133)))):
                raise ValueError("not equal quotas and prices for every position")
        save(w/"buy.json", dict(**binding, mask=write_array(w/"candidate.npy",mask),
             debits=write_array(w/"debits.npy",buyer.debits), hybrid=write_array(w/"hybrid.npy",hybrid)))
        return
    buy = json.loads(checked(w/"buy.json", pin))
    err = json.loads((s/"error.json").read_bytes())
    if (any(buy[k] != v for k,v in binding.items()) or err["policy"] != binding["policy"]
            or err["capture"] != policy["capture"] or err["panel_seal"] != binding["panel"]
            or err["stage_reads"] != [448,448,224] or err["native_endpoint_checks"] != 128):
        raise ValueError("unrelated upper endpoints")
    errors = array(s/"error.npy", err["errors"])
    m, d, h = (array(w/(k+".npy"),buy[n]) for k,n in (
        ("candidate","mask"), ("debits","debits"), ("hybrid","hybrid")))
    verify_ledger(fixed,m,d)
    comparison = evaluate(errors, fixed, m, (84,133))
    control = evaluate(errors, fixed, h, (84,133))
    half = lambda mask: (errors*~mask).reshape(2,-1).sum(1)
    versus = (1-half(m)/half(h)).tolist()
    save(w/"decision.json", dict(**binding, buy=pin,error=digest(s/"error.json"),primary=comparison,
         hybrid_vs_fixed=control, candidate_vs_hybrid_halves=versus,
         swaps_by_family=[int((d[:,p::2]>=0).sum()) for p in (0,1)], positions=1024, bytes_per_position=CAP,
         promote=bool(comparison["pass"] and min(versus)>0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work", type=Path)
    ap.add_argument("oldfit", type=Path)
    ap.add_argument("phase", choices=("fit","buy","score"))
    ap.add_argument("--buy-pin")
    a = ap.parse_args()
    run(a.work, a.oldfit, a.phase, a.buy_pin)
