"""Check one measured full-model step against a previously sealed constant-high execution."""
import re


def host_limit(label,observed):
    if label not in ("1536","4096") or observed!=[int(label)<<20,0]:
        raise ValueError("unregistered or unequal host/swap ceiling")
    return int(label)


def host_outcome(peaks,mib):
    if mib not in (1536,4096) or not peaks or any(type(n)!=int or n<=0 for n in peaks.values()):
        raise ValueError("missing registered host peaks")
    overs={k:n-(mib<<20) for k,n in peaks.items() if n>mib<<20}
    return dict(all_within=not overs,overshoot_bytes=overs)


def verify_step(r,j,expected):
    _verify(r,j,expected,2071461888,160)


def verify_packed(r,j,expected):
    if r.get("packed_cache")!=1073479680 or r.get("entries")!=87:
        raise ValueError("incorrect first-use common admission")
    _verify(r,j,expected,2071461888-(1073479680 if j else 0),73 if j else 160)


def _verify(r,j,expected,common,calls):
    extra=0 if j in (4,5,6) else 210
    paid=(1596+extra)<<20
    if (j not in range(9) or r["step"]!=j or r["common"]!=[common,calls]
            or r["gates"]!=[paid,672 if extra else 448] or r["guest"]!=common+paid
            or r["held"]!=((210<<20) if 3<=j<=6 else 0)
            or not 0<r["reserved"]<=2560<<20 or r["kv_bytes"]!=262144*(16+j)
            or len(expected)!=2 or any(not re.fullmatch("[0-9a-f]{64}",h) for h in expected)
            or r["hashes"]!=expected or r["ns"]<=0):
        raise ValueError("whole-model IO, memory, score or KV identity failed")
