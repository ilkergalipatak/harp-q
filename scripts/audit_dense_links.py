"""Offline lower bounds for the completed Mistral four-token panel on its original Linux host."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess

from harpq.integrity import sha256_file
from harpq.link_floor import link_budget,nonresident_codes
from harpq.repaired_envelope import PACKAGE

ENVELOPE='dd4fd5aca5120e9576c1c07c13423e0ccae1c01d2a613e0777eeb05175c1cf9e'


def bound_json(path,digest):
    if sha256_file(path)!=digest:raise ValueError(f'wrong input digest: {path}')
    return json.loads(path.read_bytes())


def machine(weights,packs):
    # Deliberately restricted to the measured machine, not a general storage-topology probe.
    mount=subprocess.check_output(['findmnt','-n','-o','SOURCE,FSTYPE','-T',str(weights)],text=True).split()
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,pci.bus_id','--format=csv,noheader'],text=True).strip()
    if mount!=['/dev/nvme0n1p4','ext4'] or gpu.lower()!='nvidia geforce rtx 4090, 00000000:01:00.0':
        raise ValueError('not the original single-NVMe / single-GPU machine')
    nvme=Path('/sys/class/nvme/nvme0/device').resolve()
    block=Path('/sys/class/block/nvme0n1p4').resolve()
    if nvme not in block.parents or weights.stat().st_dev!=os.stat(mount[0]).st_rdev:
        raise ValueError('pack mount is not on the measured controller')
    topology={}
    for key,device,lanes in [('ssd',nvme,4),('h2d',Path('/sys/bus/pci/devices/0000:01:00.0'),16)]:
        speed=(device/'max_link_speed').read_text().strip();width=int((device/'max_link_width').read_text())
        if (speed,width)!=('16.0 GT/s PCIe',lanes):raise ValueError('different hardware link')
        topology[key]=dict(device=device.name,maximum=speed,lanes=width,bytes_per_s=2_000_000_000*width)
    for pack in packs:
        path=weights/pack['name'];size=pack['size']
        with path.open('rb') as f:
            st=os.fstat(f.fileno())
            if st.st_dev!=weights.stat().st_dev or st.st_size!=size or (size and (
                    st.st_blocks*512<size or os.lseek(f.fileno(),0,os.SEEK_HOLE)!=size)):
                raise ValueError('cannot equate sparse, remote or missing pack extents with link traffic')
    return dict(mount=mount,gpu=gpu,links=topology)


def audit(root,envelope):
    d=bound_json(envelope,ENVELOPE);full=root/'fixtures/full'
    r=bound_json(full/'receipt.json',PACKAGE);cat=bound_json(full/'weights/manifest.json',r['manifest_sha256'])
    if len(cat['matrices'])!=224 or len(cat['packs'])!=5:raise ValueError('incomplete dense model')
    weights=sum(math.prod(m['original_shape']) for m in cat['matrices'])
    machine_info=machine(full/'weights',cat['packs'])
    links=[machine_info['links'][k]['bytes_per_s'] for k in ('ssd','h2d')]
    rows={v['name']:v for v in d['rows']}
    if len(d['rows'])!=12 or len(rows)!=12:raise ValueError('incomplete four-token panel')
    for name,row in rows.items():
        scoped=bound_json(root/name/'scope.json',row['scope'])
        if scoped['rc'] or scoped['cold_resident_pages'] or len(row['tokens'])!=4:raise ValueError('bad original run')
    results={}
    for h in (2,4):
        for rep in ('A','B'):
            native=rows[f'harp{h}{rep}'];p=2 if h==2 else 3
            s,g=native['ssd'],native['h2d']
            if (native['prefix']!=[2,p,p,p,p] or len(g)!=len(s) or len(s)!=5 or len(set(s[2:]))!=1
                    or len(set(g[2:]))!=1 or any(a<b for a,b in zip(native['native_blocks'],s,strict=True))):
                raise ValueError('wrong traffic or precision history')
            for arm in ('q4','q6'):
                control=rows[f'{arm}{h}{rep}']
                if control['tokens']!=native['tokens'] or len(control['decode_ns'])!=3:raise ValueError('unmatched outputs')
                target=int(median(control['decode_ns']))
                def limit(pair):return link_budget(*pair,*links,target)
                gb=1<<30;mb=1<<20
                cold_target=control['launch_to_token_ns']+sum(control['decode_ns'])
                cold=link_budget(sum(s),sum(g),*links,cold_target);cold.pop('min_tokens_per_sweep')
                results[f'{arm}-{h}-{rep}']=dict(control_intervals_ns=control['decode_ns'],prefix=p,
                    actual_warm=limit((s[-1],g[-1])),actual_cold_four=cold,
                    codes_only_cache=limit(nonresident_codes(weights,p,256*mb,(256 if h==2 else 1280)*mb)),
                    codes_only_entire_memory=limit(nonresident_codes(weights,p,2560*mb,h*gb)))
    return dict(machine=machine_info,receipt=PACKAGE,manifest=r['manifest_sha256'],audit=ENVELOPE,
                projection_weights=weights,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','envelope','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();result=audit(a.root,a.envelope)
    with a.out.open('x') as f:json.dump(result,f,sort_keys=True,allow_nan=False)
