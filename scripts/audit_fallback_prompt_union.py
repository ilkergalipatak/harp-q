"""Independently reconcile actual joint prompt reads/copies and all logits with serial rows."""
import argparse,json
from io import BytesIO
from pathlib import Path
import numpy as np
from audit_fallback_history import GPU,read,bound_bytes,verify_admission,check_queue,position_queue,admission_limits

MATCHED='c88a35545bb5eded902ab736858610f7f9d9d4ff8e2b81a18e991563ff798c24'
PROJECTION='7ef7f9eb3ab7cbf5b85104753a6866ced45b697608717d198e35ae2f7c5847af'

def audit(root,run,pin):
    m=read(root/'matched.json',MATCHED);donor=root/'runs/learned'
    before=read(donor/'result.json',m['raw']['learned'],8<<20);r=read(run/'result.json',pin,8<<20)
    projected=read(root/'reference-replay.json',PROJECTION)['learned']['prompt_down_reuse_projection']
    verify_admission(GPU,r['idle'])
    if (r['gpu']!=GPU or r['arm']!='learned-prompt-union' or not m['qualified'] or
        any(r[k]!=before[k] for k in ('boot','gpu','kernel','catalog','table','table_h2d','pool','slots',
                                      'shared_file','shared_device')) or r['scope']==before['scope'] or
        r['inputs']!=before['inputs'][:16] or r['predictions']!=before['predictions'][:16] or
        not 0<r['host_peak']<=2<<30 or not 0<r['peak']<=admission_limits(2)[2] or
        any(r['events'][k]!='0' for k in ('oom','oom_kill'))):raise ValueError('wrong admission or controls')
    with (np.load(BytesIO(bound_bytes(donor/'outputs.npz',before['out'],32<<20)),allow_pickle=False) as a,
          np.load(BytesIO(bound_bytes(run/'outputs.npz',r['out'],16<<20)),allow_pickle=False) as b):
        for k,want,dtype in [('logits',(16,32000),'f4'),('up',(16,32,472),'u2'),('down',(16,32,112),'u2')]:
            if (b[k].shape!=want or b[k].dtype!=np.dtype(dtype) or b[k].tobytes()!=a[k][:16].tobytes()):
                raise ValueError('changed '+k)
        up=b['up'];down=b['down']
    old=before['steps'][0];st,=r['steps']
    if (any(st[k]!=old[k] for k in ('start','count','kv','row','base','sources')) or
        st['staging']!=[7344128,14684160] or st['ns']<=0 or st['down'] or len(st['groups'])!=32):
        raise ValueError('prefill traversal')
    file=h2d=st['row'];df=dh=0;card=0;nread=ndma=0
    for _,_,f,h in st['base']:file+=f;h2d+=h
    for j in range(16):
        f,h,_=check_queue(up[j],position_queue(st['up'],32,16,j));file+=f;h2d+=h
    for i,g in enumerate(st['groups']):
        ids=np.unique(down[:,i]);nc=len(ids);card+=nc
        expected=[[0,12288]]
        for group in np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1):
            expected.append([12288+int(group[0])*65536,len(group)*65536])
        if g['layer']!=i or g['reads']!=expected:raise ValueError('extra or missing direct range')
        transfers=g['copies'];maps=[[j*4096,0,4096] for j in range(16)]
        if transfers[-16:]!=maps:raise ValueError('missing row-specific maps')
        off=0
        for src,dst,size in transfers[:-16]:
            if (src,dst)!=(65536+off,4096+off) or size%65536 or not 0<size<=112*65536:
                raise ValueError('invalid DMA span')
            off+=size
        if off!=nc*65536 or len(transfers[:-16])!=(nc+111)//112:raise ValueError('incomplete body cover')
        df+=sum(b for _,b in g['reads']);dh+=sum(b for _,_,b in transfers);nread+=len(expected);ndma+=len(transfers)
    if [card,df,dh]!=[projected[k] for k in ('union_bands','modeled_file','modeled_h2d')]:
        raise ValueError('cost projection did not transfer')
    return dict(passed=True,receipt=pin,donor=m['raw']['learned'],logits=16*32000,up_down_routes=[512,512],
                distinct_bodies=card,direct_ranges=nread,copy_calls=ndma,down_file_h2d=[df,dh],
                prefill_file_h2d=[file+df,h2d+dh],serial_file_h2d=m['arms']['learned']['prefill_file_h2d'],
                host_peak=r['host_peak'],reserved_peak=r['peak'],staging=st['staging'],
                descriptive_union_serial_seconds=[st['ns']/1e9,old['ns']/1e9])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    p.add_argument('run',type=Path);p.add_argument('pin');a=p.parse_args()
    print(json.dumps(audit(a.root,a.run,a.pin),sort_keys=True,allow_nan=False))
