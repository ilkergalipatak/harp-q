"""Keep all eight observed requests, including failed numerical admissions. No clocks."""
import argparse
import json
from pathlib import Path
from audit_mc1_quarter import archive,audit,read,require
from harpq.lazy_experts import bound_bytes
from harpq.mc1_partial_slot import BAND_BYTES,screen
from harpq.mc1_quarter import cases


def report(root,midroot,confirm,lang,pin):
    q=read(root/'verified.json',pin)
    require(q==audit(root,midroot,confirm,lang,q['ledger']) and q['scope_count']==48)
    pins={name:h for h,name in (v.split() for v in bound_bytes(root/'receipts.sha256',q['ledger'],64<<10).decode().splitlines())}
    periods={};checks=[]
    for tag,g,row,key,arm,role in cases():
        if role!='physical':continue
        ref=q['periods'][tag];rec=read(root/tag/'result.json',pins[tag+'/result.json'])['panels']['own']
        _,c=archive(root/tag/'own.npz',rec['archive'],15+len(ref['tokens']))
        v=periods[tag]=screen(c)
        for i,(p,old) in enumerate(zip(v['phases'],ref['phases'],strict=True)):
            require(old['forecast_match'] and p['legacy_bands']==old['misses']*59 and p['legacy_extents']==old['read_requests'])
            f,h=old['file_h2d'];p['measured_file_h2d']=[f,h]
            p['candidate_file']=f-(p['legacy_bands']-p['read_bands'])*BAND_BYTES
            for cap in (1,4):
                p[f'candidate_h2d_{cap}']=h-(p['legacy_bands']-p[f'h2d_bands_{cap}'])*BAND_BYTES
            if arm=='fixed-retain' or i:
                require(p['candidate_file']==f and p['candidate_h2d_4']==h and p['source_extents']==old['read_requests'])
            else:checks.append(100*p['candidate_file']<=95*f and 100*p['candidate_h2d_4']<=95*h
                               and p['source_extents']<=old['read_requests'])
        v['issued_reference_passed']=ref['passed']
    require(len(checks)==16)
    return dict(qualification=pin,periods=periods,engineering_screen=all(checks),cells_passing=sum(checks),
                physical_measurement=False,unit_band_bytes=BAND_BYTES)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','midroot','confirm','lang'):p.add_argument(k,type=Path)
    p.add_argument('pin');a=p.parse_args()
    print(json.dumps(report(**vars(a)),sort_keys=True,allow_nan=False))
