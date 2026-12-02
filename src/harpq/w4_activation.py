"""Small independent references for the equal-byte B1 activation study."""
import numpy as np
import re

FIT='33e0fc0d51f295a14e7fed601714ff719c3c2e9fbb2256dac12b553fea59af6d'
CATALOG='349d5bcac16da29114b826fe00a4872164bf142f740f3d47fa7d926702c44956'
TIERS=('wide4','wide6','wide8','gate6','up6','alt6','both8')

def wide8_stages(n,index,bank,variants):
    if n not in bank:
        for j,(size,pin) in enumerate(zip(index[n]['size'],index[n]['sha'],strict=True)):
            yield 'attention',str(j),size,pin
        return
    down=tier_mode('wide8',n)=='t8'
    for k in (('g0','t1','t2','t3') if down else ('g0','t1')):
        diag=not down and k=='t1'
        yield ('diag' if diag else 'bank'),k,bank[n]['sizes'][k],(variants[n]['sha']['diag'] if diag else bank[n]['sha'][k])

def compact_floors(payload,gpu_pool,host_pool):
    """Unavoidable warm H2D / guest file bytes for a dense all-GPU step.

    Assume fixed resident pools and an ideal byte-granular placement. Excludes
    padding, embedding, KV, and any transfer that is not a projection payload.
    This is not a time estimate or a bound on a different CPU compute split.
    """
    if any(type(v)!=int or v<0 for v in (payload,gpu_pool,host_pool)):
        raise ValueError('expected nonnegative byte counts')
    missing=max(0,payload-gpu_pool)
    return missing,max(0,missing-host_pool)

def tier_mode(arm,name):
    m=re.fullmatch(r'model\.layers\.(\d+)\.mlp\.(gate|up|down)_proj',name)
    if arm not in TIERS or not m or int(m[1])>=32:raise ValueError('invalid donor or name')
    if m[2]=='down':return 't'+arm[-1]
    donor={'gate6':'gate','up6':'up','alt6':('gate','up')[int(m[1])%2]}.get(arm)
    return 'g2' if (arm=='both8' or m[2]==donor) else 'diag'

def replacement(old,variants,arm):
    if set(old)!=set(variants) or arm not in ('uniform','diag','block'):raise ValueError('wrong replacement roster')
    out={}
    for n,v in variants.items():
        m=old[n];sha=v['sha']
        if (m['shape']!=v['shape'] or v['size']!=m['sizes']['t1'] or
                any(sha[k]!=m['sha'][k] for k in ('g0','t1')) or not re.fullmatch('[0-9a-f]{64}',sha[arm])):
            raise ValueError('replacement changed a parent or its budget')
        out[n]=dict(shape=m['shape'],sizes={k:m['sizes'][k] for k in ('g0','t1')},
                    sha={'g0':sha['g0'],'t1':sha[arm]},limit=2)
    return out

def distinct_windows(train,dev):
    def grams(rows):
        if rows.ndim!=2 or rows.dtype!='<i8' or rows.shape[1]<16:raise ValueError('invalid split')
        return {r[j:j+16].tobytes() for r in rows for j in range(len(r)-15)}
    if grams(train)&grams(dev):raise ValueError('fit and dev share a 16-token sequence')

def feedback(original,levels,gram,exact):
    w=np.asarray(original,'f8');v=w.copy();h=np.asarray(gram,'f8')
    if (w.shape!=(128,) or levels.shape!=(128,4) or exact.shape!=(128,) or exact.dtype!=bool or
            h.shape!=(128,128) or not np.isfinite(h).all() or not np.allclose(h,h.T)):
        raise ValueError('wrong feedback group')
    damp=.01*np.diag(h).mean()
    if damp<=0:raise ValueError('empty activation group')
    u=np.linalg.cholesky(np.linalg.inv(h+np.eye(128)*damp)).T
    k=np.empty(128,'u1')
    for j in range(128):
        k[j]=np.argmin(abs(levels[j]-v[j]))
        q=w[j] if exact[j] else levels[j,k[j]]
        v[j+1:] -= (v[j]-q)/u[j,j]*u[j,j+1:]
    return k
