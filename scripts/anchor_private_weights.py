"""Materialize just the frozen Mistral runtime inputs from local sources, never download weights."""
import argparse,ctypes as ct,json,math,mmap,os
from pathlib import Path
from audit_anchor_confirmation import MANIFEST,check_table
from audit_anchor_decode import QUALITY
from score_llama_control import GGUF
from harpq.anchor_private import create_copies,check_copies,check_copy_identities
from harpq.anchor_shared import SHARED,shared_shapes
from harpq.lazy_experts import bound_bytes
from budget_scope import cold_private


def inventory(packs,shared,quality,table):
    raw=bound_bytes(packs/'manifest.json',MANIFEST,1<<20);idx=json.loads(raw)['matrices']
    sm=bound_bytes(shared/'shared.json',SHARED,65536);tensor=json.loads(sm)['tensors']
    qraw=bound_bytes(quality,QUALITY,65536);q=json.loads(qraw);sha=q['tables']['chosen'];t=bound_bytes(table,sha,224)
    if not q['verdict']['advance'] or q['bill']!=check_table(idx,t,4,1):raise ValueError('wrong frozen table')
    h={'packs/manifest.json':(len(raw),MANIFEST),'shared/shared.json':(len(sm),SHARED),
       'quality.json':(len(qraw),QUALITY),'chosen.bin':(len(t),sha)}
    for n,d in zip(sorted(idx),t,strict=True):
        for i in range(d):h[f'packs/{n}.{i}']=(idx[n]['size'][i],idx[n]['sha'][i])
    for n,shape in shared_shapes().items():h['shared/'+n]=(2*math.prod(shape),tensor[n])
    return h


def q4_inventory():return {'model.gguf':(4368439488,GGUF)}


def resident(p):
    size=p.stat().st_size;count=(size+mmap.PAGESIZE-1)//mmap.PAGESIZE
    with p.open('rb') as f,mmap.mmap(f.fileno(),size,access=mmap.ACCESS_COPY) as mapping:
        addr=ct.addressof(ct.c_char.from_buffer(mapping));vec=(ct.c_ubyte*count)()
        if ct.CDLL(None,use_errno=True).mincore(ct.c_void_p(addr),ct.c_size_t(size),vec):raise OSError(ct.get_errno(),'mincore')
        return count,sum(v&1 for v in vec)


def cold(root,arm,seal,seal_sha):
    meta=json.loads(bound_bytes(seal,seal_sha,1<<20))[arm];where=root/arm
    expected=(q4_inventory() if arm=='q4' else inventory(where/'packs',where/'shared',where/'quality.json',where/'chosen.bin'))
    files=check_copy_identities(where,expected,meta)
    if not os.statvfs(where).f_flag & os.ST_RDONLY:raise ValueError('fixture must be mounted read-only in worker namespace')
    before=sum(resident(p)[1] for p in files)
    check_copies(where,expected,meta)
    pages=cold_private(where,files)
    # Separate sweep after every eviction: verification reads no model bytes.
    state={str(p.relative_to(where)):list(resident(p)) for p in files}
    if any(n!=0 for _,n in state.values()) or sum(n for n,_ in state.values())!=pages:raise ValueError('not cold')
    check_copy_identities(where,expected,meta)
    return dict(seal=seal_sha,arm=arm,files=len(files),bytes=sum(x[0] for x in expected.values()),
                page_size=mmap.PAGESIZE,pages=pages,before=before,after=state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','packs','shared','quality','table','gguf'):p.add_argument(n,type=Path)
    a=p.parse_args();a.root.mkdir(mode=0o700);h=inventory(a.packs,a.shared,a.quality,a.table)
    src={n:((a.packs if n.startswith('packs/') else a.shared)/n.split('/',1)[1] if '/' in n
            else a.quality if n=='quality.json' else a.table) for n in h}
    harp=create_copies(a.root/'harp',h,src);q4=create_copies(a.root/'q4',q4_inventory(),{'model.gguf':a.gguf})
    with (a.root/'seal.json').open('x') as f:json.dump(dict(harp=harp,q4=q4),f,sort_keys=True)
