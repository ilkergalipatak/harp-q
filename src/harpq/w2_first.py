"""B1 development codec. Fits W2 assignments first; no HQRA byte is reinterpreted."""
from hashlib import sha256
import numpy as np
from .anchor_packets import HDR,_pack
from .integrity import crc32c

TAGS={'s':('s0','s1'),'g':('g0','g1'),'t':('g0','t1','t2','t3')}
WIDTH={'s0':34,'g0':36,'s1':32,'g1':32,'t1':34,'t2':34,'t3':34}
MAGIC=b'HQBF0001'

def role_arm(arm,name):
    parent,role=arm.split('-')
    if parent not in ('s4','g4') or role not in ('gate','up','down') or not name.endswith(('.mlp.gate_proj','.mlp.up_proj','.mlp.down_proj')):
        raise ValueError('unknown role counterfactual')
    return ('g4' if parent=='s4' else 's4') if name.endswith('.mlp.'+role+'_proj') else parent

def source_names(keys):
    from .ffn_floor import NAMES
    roster=set(keys)
    return [(n,n+'.weight') for n in NAMES if n+'.weight' in roster]

def length(c,tag):
    if tag not in WIDTH or type(c)!=int or c<128 or c%128:raise ValueError('invalid B1 group geometry')
    return c*WIDTH[tag]+32*(tag[1]=='1')

def size(c,tag):return (HDR.size+length(c,tag)+4095)//4096*4096

def wrap(n,row,c,tag,parent,body,crc=crc32c):
    d=int(tag[1])
    if (not n or row<0 or row%128 or len(parent)!=32 or (parent==bytes(32))!=(d==0) or
            len(body)!=length(c,tag)):raise ValueError('invalid B1 frame or ancestor')
    h=HDR.pack(MAGIC,row,c,d,sha256((n+':'+tag).encode()).digest(),parent,sha256(body).digest(),crc(body))
    return h+body+bytes(size(c,tag)-len(h)-len(body))

def unwrap(f,n,row,c,tag,parent,crc=crc32c):
    b=f[HDR.size:HDR.size+length(c,tag)]
    if len(f)!=size(c,tag) or f!=wrap(n,row,c,tag,parent,b,crc):raise ValueError('invalid B1 identity, padding or integrity')
    return b

def _round(x):return x.astype('<f2').astype('f4')

def base(x,mode):
    x=np.asarray(x,dtype='f4')
    if mode not in TAGS or x.ndim!=2 or x.shape[1]!=128 or not np.isfinite(x).all() or np.abs(x).max()>65504:
        raise ValueError('expected finite representable groups')
    v=abs(x);total=v.sum(1,keepdims=True,dtype='f8');s=(total/(128*1.5)).astype('f4')
    for _ in range(8):
        hi=v>2*s;cnt=hi.sum(1,keepdims=True);sm=np.where(hi,v,0).sum(1,keepdims=True,dtype='f8')
        s=((total+2*sm)/(128+8*cnt)).astype('f4')
    a,b=s,3*s
    if mode!='s':
        for _ in range(8):
            hi=v>(a+b)*.5;cnt=hi.sum(1,keepdims=True);sm=np.where(hi,v,0).sum(1,keepdims=True,dtype='f8')
            a=np.where(cnt<128,(total-sm)/np.maximum(128-cnt,1),a).astype('f4')
            b=np.where(cnt,sm/np.maximum(cnt,1),b).astype('f4')
    a=_round(a);b=3*a if mode=='s' else _round(b)
    return a,b,v>(a+b)*.5

def table(x,mode):
    v=abs(np.asarray(x,'f4').reshape(-1,128));a,b,hi=base(v,mode);t=(a+b)*.5
    span=(np.maximum(_round(v.max(1,keepdims=True))-t,0) if mode=='t' else b-t)
    out=[]
    for mask,origin,width,init in [(~hi,0,t,[.12,.36,.61,.86]),(hi,t,span,[.1,.3,.52,.82] if mode=='t' else [.2,.85,1.8,3.3])]:
        z=(v-origin)[mask].astype('f8');w=np.broadcast_to(width,v.shape)[mask].astype('f8')
        grid=np.array(init,'f8')
        for _ in range(10):
            k=sum((z>w*p).astype('i1') for p in (grid[:-1]+grid[1:])*.5)
            den=np.bincount(k,weights=w*w,minlength=4);num=np.bincount(k,weights=w*z,minlength=4)
            grid=np.sort(np.divide(num,den,out=grid.copy(),where=den>0))
        out.extend(grid)
    return np.asarray(out,'<f4').reshape(2,4)

def _digits(b,c):
    v=np.frombuffer(b,'u1');return ((v[:,None]>>np.array([0,2,4,6],'u1'))&3).reshape(c,128)

def encode(x,mode,cb):
    x=np.asarray(x,'f4')
    if x.ndim!=2 or x.shape[0]!=128:raise ValueError('expected one output stripe')
    _,c=x.shape;length(c,TAGS[mode][0]);v=x.reshape(c,128);mag=abs(v)
    a,b,hi=base(v,mode);sign=np.signbit(v);t=(a+b)*.5
    p=[a.astype('<f2').tobytes()+(b.astype('<f2').tobytes() if mode!='s' else b'')+_pack(2*sign+hi)]
    maxv=_round(mag.max(1,keepdims=True));span=np.maximum(maxv-t,0) if mode=='t' else b-t
    cb=np.asarray(cb,'<f4')
    if cb.shape!=(2,4) or not np.isfinite(cb).all() or (np.diff(cb,axis=1)<0).any():raise ValueError('bad child table')
    mid=(cb[:,:-1]+cb[:,1:])*.5
    k=sum(np.where(hi,mag>t+span*mid[1,i],mag>t*mid[0,i]).astype('u1') for i in range(3))
    p.append(cb.tobytes()+(maxv.astype('<f2').tobytes() if mode=='t' else b'')+_pack(k))
    if mode=='t':
        y=np.where(hi,t+span*cb[1,k],t*cb[0,k])*np.where(sign,-1.,1.).astype('f4')
        for _ in (2,3):
            e=v-y;lo=e.min(1,keepdims=True);up=e.max(1,keepdims=True)
            s=_round(np.where(-lo>up,lo,up)*.5)
            z=np.rint(e/np.where(s!=0,s,1)).clip(-1,2)
            p.append(s.astype('<f2').tobytes()+_pack(z+1));y+=s*z
    return tuple(p)

def decode(p,mode,c):
    tags=TAGS[mode]
    if not 1<=len(p)<=len(tags) or any(len(z)!=length(c,tag) for z,tag in zip(p,tags)):
        raise ValueError('incomplete B1 prefix')
    def scal(z,off=0):
        v=np.frombuffer(z,'<f2',count=c,offset=off).astype('f4')[:,None]
        if not np.isfinite(v).all():raise ValueError('invalid scale')
        return v
    a=scal(p[0]);b=3*a if mode=='s' else scal(p[0],2*c)
    if (a<0).any() or (b<a).any():raise ValueError('invalid base centroids')
    k=_digits(p[0][-32*c:],c);hi=(k&1)!=0;sg=np.where(k>=2,-1.,1.).astype('f4')
    y=sg*np.where(hi,b,a)
    if len(p)>1:
        t=(a+b)*.5;cb=np.frombuffer(p[1],'<f4',count=8).reshape(2,4)
        if not np.isfinite(cb).all() or cb.min()<0 or (np.diff(cb,axis=1)<0).any():raise ValueError('invalid child levels')
        width=np.maximum(scal(p[1],32)-t,0) if mode=='t' else b-t
        k=_digits(p[1][-32*c:],c);y=sg*np.where(hi,t+width*cb[1,k],t*cb[0,k])
    for z in p[2:]:y+=scal(z)*(_digits(z[2*c:],c).astype('f4')-1)
    return y.reshape(128,c)
