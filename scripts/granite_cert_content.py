"""Restore only duplicate score/route blobs from sealed native GPU output, never clock/I/O."""
import argparse
import os
from pathlib import Path
from audit_granite_cert_clock import sealed
from audit_granite_pair import read,require
from granite_clock_content import rehydrate
from granite_pair_clock import orient
from harpq.granite_cert_clock import clock_jobs
from harpq.integrity import sha256_file


def restore_blob(src,dst,width,i,source_pin,measured_pin,cache):
    key=(source_pin,width,i%2)
    if key not in cache:
        if i%2==0:
            require(src.stat().st_size==10*width and sha256_file(src)==source_pin,'damaged GPU source')
            cache[key]=(source_pin,src)
        else:
            if dst.exists():
                # Check order against source, not just bytes against destination receipt.
                import hashlib
                h=hashlib.sha256()
                require(src.stat().st_size==10*width and sha256_file(src)==source_pin,'damaged GPU source')
                with src.open('rb') as f:
                    for j in orient(i):f.seek(j*width);h.update(f.read(width))
                require(h.hexdigest()==measured_pin,'invalid reversed witness')
            else:rehydrate(src,dst,width,orient(i),source_pin,measured_pin)
            cache[key]=(measured_pin,dst)
    digest,example=cache[key]
    require(digest==measured_pin and sha256_file(example)==digest,'wrong measured order or changed archive')
    if dst.exists():require(sha256_file(dst)==digest,'existing blob disagrees with measured receipt')
    else:os.link(example,dst)


def restore(d,qpin,cpin=None):
    q=sealed(d,False,qpin);cache={}
    for measure,pin in [(False,qpin)]+([(True,cpin)] if cpin else []):
        pins=sealed(d,measure,pin)
        for b,tag,_,k,i in clock_jobs(measure):
            base=f'tight/qA-{k}';target=f'{b}/{tag}';key='/period.json'
            source=read(d/(base+key),q[base+key]);actual=read(d/(target+key),pins[target+key])
            for f,name,size in [('scores.bin','scores',32*49152*4),('routes.bin','routes',32*24*8*4)]:
                restore_blob(d/base/f,d/target/f,size,i,source[name],actual[name],cache)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path)
    p.add_argument('qualification_pin');p.add_argument('--clock-pin')
    a=p.parse_args();restore(a.study,a.qualification_pin,a.clock_pin)
