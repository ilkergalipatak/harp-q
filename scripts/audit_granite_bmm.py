"""Replay model-free, GPU-0 numerical and memory evidence. No latency result."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
from harpq.granite_vendor_witness import cases
from harpq.integrity import sha256_file

GOLD="5fe585206eb0c5ed6f377ebe37f34fb9c9711d540107110397e5e33c6249e5d4"
INPUT="db1576d9b4689ccc96cdbecbab76afce8cfe5d97f4780da39bde9d6c27779bbd"

def require(ok,msg):
    if not ok: raise ValueError(msg)

def run(root):
    count=sum(16*(n+64) for n,_ in cases());zero=sha256(bytes(2*count)).hexdigest()
    require(sha256_file(root/'golden/reference')==GOLD and sha256_file(root/'golden/operands')==INPUT,
            "changed independent BF16 panel")
    result={}
    for budget,host,cap,ballast in (("tight",224,288,290611312),("wide",384,320,321282160),
                                     ("diagnostic",1536,288,290611312)):
        modes=("vendor",) if budget=="diagnostic" else ("control","vendor","compact")
        for mode in modes:
            for rep in (1,2):
                key=f"{budget}/{mode}-{rep}"; d=root/key
                log=(d/"native.log").read_text().splitlines()
                def single(tag):
                    rows=[s.split()[1:] for s in log if s.startswith(tag+" ")]
                    require(len(rows)==1,tag)
                    return list(map(int,rows[0]))
                require(single('GXPROBE')==[cap<<20,cap*5*(1<<17),2],"guard unavailable")
                fill,before,after=single('GNBALLAST')
                require(fill==ballast and abs((before-after)-fill)<(2<<20),"insensitive memory screen")
                if mode=="vendor":
                    require(single("GNVERSION")==[120604],"reference cuBLAS version")
                if mode=="vendor" and budget!="diagnostic":
                    reason=(d/"oom.txt").read_text();unit=(d/"unit").read_text().strip()
                    require((d/"output").stat().st_size==0 and
                            unit+": Failed with result 'oom-kill'." in reason and
                            not any(s.startswith('GNDELTA ') for s in log),"unproven memory failure")
                    result[key]=dict(oom=True,outputs=0)
                    continue
                scope=(d/"scope").read_text().splitlines()
                events=dict(s.split() for s in scope[4:]);peak=int(scope[3])
                require(scope[:3]==['rc 0',str(host<<20),'0'] and 0<peak<=host<<20
                        and events['oom']==events['oom_kill']=='0',"host scope")
                require(single('GXBUDGET')==[cap<<20,ballast+1118208,ballast+1118208,0,0,0],"engine ledger")
                fill,room,delta,n=single('GNDELTA')
                require(fill==ballast and room==(cap<<20)-fill and n==280 and delta>0,"free-memory delta")
                require(sha256_file(d/'output')==(zero if mode=="control" else GOLD),"wrong output bits")
                if mode!='control':
                    require(json.loads((d/'compare.json').read_text())==
                            dict(differences=[],outputs=count,products=560),"component audit")
                result[key]=dict(host_peak=peak,device_sampled_delta=delta,headroom=room,
                                 output=zero if mode=="control" else GOLD)
    return dict(exact_components=count,products=560,diagnostic_only=True,cells=result)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    print(json.dumps(run(p.parse_args().root),sort_keys=True))
