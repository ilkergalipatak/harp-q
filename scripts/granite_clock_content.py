"""Rehydrate scores/routes on a replay host; never synthesize measured clocks or I/O records."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from audit_granite_pair import PREVIOUS, ledger
from audit_granite_control import read, require
from granite_pair_clock import orient, sequence
from harpq.integrity import sha256_file


def rehydrate(src, dst, row_bytes, order, source_pin, measured_pin):
    """Copy request slices only when the assembled bytes match the actual worker's digest."""
    require(sorted(order)==list(range(10)) and row_bytes>0,'invalid request permutation')
    require(src.stat().st_size==10*row_bytes and sha256_file(src)==source_pin,'unqualified source bytes')
    digest=sha256()
    with src.open('rb') as old, NamedTemporaryFile(dir=dst.parent) as tmp:
        for i in order:
            old.seek(i*row_bytes);row=old.read(row_bytes)
            require(len(row)==row_bytes,'short source slice')
            digest.update(row);tmp.write(row)
        require(digest.hexdigest()==measured_pin,'assembled content differs from measured worker')
        tmp.flush()
        os.link(tmp.name,dst)  # publish a complete verified file without replacing an existing one


def restore(root,study,measured_ledger):
    require(sha256_file(study/'receipts.sha256')==measured_ledger,'wrong clock ledger')
    pins=ledger(study/'receipts.sha256')
    require(set(pins)=={f'{b}/p{i}-{k}/period.json' for b in ('tight','wide') for i in range(4)
                        for k in (0,1)},'incomplete clock ledger')
    paired=PREVIOUS.with_name('granite-paired-native.sha256')
    originals={'paired':(root/'paired-native-v1',ledger(paired)),
               'extents':(root/'self-feed-v1',ledger(PREVIOUS))}
    count=0
    for b in ('tight','wide'):
        for i in range(4):
            layout,waves=sequence(i);old,qualified=originals[layout]
            for k in waves:
                past=f'{b}/w{k}';new=f'{b}/p{i}-{k}'
                orig=read(old/past/'period.json',qualified[past+'/period.json'])
                measured=read(study/new/'period.json',pins[new+'/period.json'])
                require(measured['layout']==orig['layout']==layout,'unexpected file layout')
                for f,key,width in (('scores.bin','scores',32*49152*4),('routes.bin','routes',32*24*8*4)):
                    dest=study/new/f
                    if dest.exists():
                        require(sha256_file(dest)==measured[key],'existing archive mismatch');continue
                    rehydrate(old/past/f,dest,width,orient(i),orig[key],measured[key]);count+=1
    return count


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('context',type=Path);p.add_argument('study',type=Path);p.add_argument('ledger_sha256')
    a=p.parse_args();print('rehydrated score/route blobs:',restore(a.context,a.study,a.ledger_sha256))
