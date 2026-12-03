"""Four distinct reference histories. Capture only target x/y, never raw KV."""
import json
import os
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import measure_elastic_host as graph
from harpq.integrity import sha256_file as H


def run(row):
    assert row in (0,1,2,3)
    d=Path(os.environ['F'])/'constant'
    assert H(d/'audit.json')==graph.packed.CONST
    path=d/f'{row//2}.paired.json'
    assert H(path)==json.loads((d/'audit.json').read_bytes())['receipts'][path.name]
    match,=[x for x in json.loads(path.read_bytes())['rows'] if x['row']==row and not x['warm']]
    init=graph.graph.HostProjections.__init__; history=graph.packed.history
    def setup(b,bank,e,names):
        init(b,bank,e,names);graph.graph.t.cuda.synchronize()
        bank.buf=graph.renew(bank.buf,48168960,os.sysconf('SC_PAGE_SIZE'))
    class Complete(Exception):pass
    def collect(e,b,net,st,order,ids,old,**kw):
        assert old['warm'] and old['row']==4 and not b.cache.values and not b.ram.values
        rows=[]
        def probe(_,args,y):
            j=len(rows);n=1 if j else 16
            x,=args
            assert x.is_cuda and y.is_cuda and x.shape==(1,n,14336) and y.shape==(1,n,4096)
            hashes=[]
            for suffix,v in (('x',x),('y',y)):
                assert v.dtype==graph.graph.t.float32 and v.is_contiguous()
                raw=v.detach().cpu().numpy().tobytes();hashes.append(sha256(raw).hexdigest())
                with open(f'{j}.{suffix}.f32','xb') as f:f.write(raw)
            rows.append(dict(j=j,tokens=n,input=hashes[0],output=hashes[1]))
        def verify(r,j,ref):
            assert ref==match['steps'][j][11:13]
            graph.host.validate_host_step(r,j,ref)
            rows[j]['hashes']=ref
        with net.model.layers[16].mlp.down_proj.register_forward_hook(probe):
            result=history(e,b,net,st,order,ids,dict(match,warm=True),**dict(kw,verify=verify))
        assert len(rows)==len(result['steps'])==9
        with open('panel.json','x') as f:
            json.dump(dict(row=row,archive=H(path),ids=H(Path(os.environ['I'])),steps=rows),f,sort_keys=True)
        raise Complete
    with patch.object(graph.graph.HostProjections,'__init__',setup),patch.object(graph.packed,'history',collect):
        try:graph.run_cold_loan.run(0,'base',False)
        except Complete:return
    raise RuntimeError('panel did not finish')


if __name__=='__main__':
    if not __debug__:raise RuntimeError('require assertions')
    run(int(sys.argv[1]))
