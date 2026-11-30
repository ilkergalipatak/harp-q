"""Guest process CPU charges (all its threads), not hardware cycles or GPU time."""
WATCH=("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","GOMP_SPINCOUNT","OMP_WAIT_POLICY")
BASE={"OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"1"}


def child_env(policy,env):
    if policy not in ("default","zero") or {k:env[k] for k in WATCH if k in env}!=BASE:
        raise ValueError("uncontrolled worker policy")
    out=dict(env)
    if policy=="zero":out["GOMP_SPINCOUNT"]="0"
    return out


def stat_ticks(pid,line):
    if not line.startswith(f"{pid} (") or ") " not in line:raise ValueError("different process")
    fields=line.rsplit(") ",1)[1].split()  # state is field 3
    if len(fields)<13:raise ValueError("short proc stat")
    return [pid,int(fields[11]),int(fields[12])]


def warm_cpu(rec,policy,pid,*,count=9):
    ticks=rec["ticks"];hz=rec["hz"]
    if (rec["policy"]!=policy or rec["env"]!=child_env(policy,BASE) or type(hz)!=int or hz<=0
        or type(count)!=int or not 2<=count<=49 or len(ticks)!=count
        or any(len(t)!=3 or t[0]!=pid or any(type(v)!=int or v<0 for v in t) for t in ticks)
        or any(a[i]>b[i] for a,b in zip(ticks,ticks[1:]) for i in (1,2))):
        raise ValueError("invalid worker policy or process CPU accounting")
    return [1000*((b[1]-a[1])+(b[2]-a[2]))/hz for a,b in zip(ticks[1:],ticks[2:])]
