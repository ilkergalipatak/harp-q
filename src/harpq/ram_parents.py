"""Registered live parent-placement experiment; up/down adaptive bodies stay on GPU."""
import re

HOST_LIB='d9c7152da3e0b70a79a1096b541470a27745f24ac4bae731c8c89b3295e016a4'

PREFIX_CASES={'healthy':(4,'all'),'all-W6':(3,'all'),'all-W4':(2,'all'),
              'ffn-W4':(2,'ffn'),'updown-W2':(1,'updown'),'ffn-W2':(1,'ffn')}


def screened_depth(name,current,case):
    if case not in PREFIX_CASES or current not in (1,2,3,4):raise ValueError('invalid prefix screen')
    limit,which=PREFIX_CASES[case]
    applies=(which=='all' or (which=='ffn' and '.mlp.' in name) or
             (which=='updown' and name.endswith(('.mlp.up_proj','.mlp.down_proj'))))
    return min(current,limit) if applies else current


def eligible(name,tier,depth):
    if tier!='ram':return False
    m=re.fullmatch(r'model\.layers\.(\d+)\.(mlp\.gate_proj|self_attn\.[qkvo]_proj)',name)
    return bool(m and int(m[1])<32 and depth==(3 if m[2]=='mlp.gate_proj' else 4))


def operand_bill(rows,cols):
    if any(type(n)!=int or n<=0 or n%128 for n in (rows,cols)):
        raise ValueError('unaligned activation boundary')
    return [cols*4,rows*4]  # D2H input, H2D output


def ram_only_floor(original_h2d,ram_capacity):
    if any(type(n)!=int or n<0 for n in (original_h2d,ram_capacity)):
        raise ValueError('invalid byte envelope')
    return max(0,original_h2d-ram_capacity)


def parent_floor(parent_payload,gpu_capacity,ram_capacity):
    if type(gpu_capacity)!=int or gpu_capacity<0:raise ValueError('invalid GPU pool')
    return ram_only_floor(ram_only_floor(parent_payload,gpu_capacity),ram_capacity)


def disk_stages(step,index):
    if step['start']<16 or len(step['base'])!=len(index) or {r[0] for r in step['base']}!=set(index):
        raise ValueError('need one warm visit to each parent')
    files=[]
    for (n,d,f,_),tier in zip(step['base'],step['sources'],strict=True):
        sizes=index[n]['size']
        if (tier not in ('disk','ram','gpu') or not 1<=d<=len(sizes) or
                f!=sum(sizes[:d])*(tier=='disk') or any(v<=0 or v%4096 for v in sizes[:d])):
            raise ValueError('inconsistent parent file charge')
        if tier=='disk':files.extend((n,j,sizes[j]) for j in range(d))
    return files


def sweep_measurements(receipt,expected,gib,lanes):
    """Price each real direct-read syscall; return wall ms excluding warm-up."""
    r=receipt; chunk=2<<20
    if (gib not in (2,4) or lanes not in (1,8) or r['host_gib']!=gib or
            r['lanes']!=lanes or r['chunk']!=chunk or r['files']!=expected or not expected or
            len(set((n,j) for n,j,_,_ in expected))!=len(expected) or
            not (r['scope'].startswith('run-') and r['scope'].endswith('.scope')) or
            r['swap']!=0 or not 0<r['peak']<=gib<<30 or
            any(r['events'][k]!='0' for k in ('oom','oom_kill')) or len(r['sweeps'])!=6):
        raise ValueError('invalid direct-read scope, file identity or count')
    total=sum(z[2] for z in expected);calls=sum((z[2]+chunk-1)//chunk for z in expected)
    for s in r['sweeps']:
        if (s['bytes']!=total or s['calls']!=calls or not s['ns']>0 or s['guest']<total):
            raise ValueError('incomplete physical parent sweep')
    return [s['ns']/1e6 for s in r['sweeps'][1:]]


def reconcile(step,index,admitted):
    """Independent inverse of the placement change, before repricing the unchanged graph."""
    expected=[n for n,d,_,_ in step['base'] if step['start'] and n in admitted]
    calls=step['host_dot']
    if [r[0] for r in calls]!=expected or len(expected)!=len(set(expected)):
        raise ValueError('missing, duplicated or reordered CPU receipt')
    host=dict((r[0],r[1:]) for r in calls); normalized=[]; saved=d2h=h2d=0
    for (n,d,f,h),tier in zip(step['base'],step['sources'],strict=True):
        if n in host:
            size,dx,uy,copy_ns,dot_ns=host[n]
            if (not eligible(n,tier,d) or (f,h)!=(0,0) or size!=admitted[n] or
                    [dx,uy]!=operand_bill(*index[n]['shape']) or min(copy_ns,dot_ns)<=0):
                raise ValueError('invalid CPU operand, placement, size or clock')
            h=size;saved+=size;d2h+=dx;h2d+=uy
        normalized.append([n,d,f,h])
    return normalized,saved,d2h,h2d
