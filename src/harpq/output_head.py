"""Bounded, read-only losslessness probe for a packed model's FP32 output matrix."""
from hashlib import sha256
import json
import os
import struct
from tempfile import NamedTemporaryFile

import numpy as np


def _slabs(f,shape,slab_rows,source_sha):
    if (len(shape)!=2 or any(type(v) is not int or not 1<=v<=65536 for v in shape)
            or type(slab_rows) is not int or not 1<=slab_rows<=128):
        raise ValueError('invalid bounded output head geometry')
    prefix=f.read(8)
    if len(prefix)!=8:raise ValueError('truncated output head header')
    size,=struct.unpack('<Q',prefix)
    if not 0<size<=65536:raise ValueError('invalid output head header size')
    raw=f.read(size)
    rows,cols=shape
    if len(raw)!=size or json.loads(raw)!={'lm_head.weight':dict(dtype='F32',shape=list(shape),
                                                               data_offsets=[0,rows*cols*4])}:
        raise ValueError('expected the single FP32 vocabulary projection')
    digest=sha256(prefix+raw)
    for i in range(0,rows,slab_rows):
        n=min(slab_rows,rows-i)*cols*4
        buf=f.read(n)
        if len(buf)!=n:raise ValueError('truncated output head')
        digest.update(buf)
        a=np.frombuffer(buf,dtype='<f4')
        if not np.isfinite(a).all():raise ValueError('non-finite output weight')
        yield a
    if f.read(1) or digest.hexdigest()!=source_sha:raise ValueError('output head source integrity failure')


def _candidate(a,fmt):
    # Compare bit patterns (also distinguishes signed zeros); do not tolerate numerical rounding.
    if fmt=='BF16':
        packed=(a.view('<u4')>>16).astype('<u2')
        expanded=packed.astype('<u4')<<16
    elif fmt=='F16':
        with np.errstate(over='ignore',under='ignore'):
            packed=a.astype('<f2')
            expanded=packed.astype('<f4').view('<u4')
    else:raise ValueError('invalid exact head format')
    return packed,int(np.count_nonzero(expanded!=a.view('<u4')))


def inspect_head(path,source_sha,shape,*,slab_rows=128):
    formats=('BF16','F16')
    wrong={t:0 for t in formats};hashes={t:sha256() for t in formats};slabs={t:[] for t in formats}
    with path.open('rb') as f:
        for a in _slabs(f,shape,slab_rows,source_sha):
            for t in formats:
                packed,n=_candidate(a,t);wrong[t]+=n
                if not wrong[t]:
                    hashes[t].update(packed);slabs[t].append(sha256(packed).hexdigest())
    chosen=next((t for t in formats if not wrong[t]),None)
    return dict(source_sha256=source_sha,shape=list(shape),slab_rows=slab_rows,exact_format=chosen,
                mismatches=wrong,compact_payload_bytes=shape[0]*shape[1]*2 if chosen else None,
                compact_sha256=hashes[chosen].hexdigest() if chosen else None,
                slab_sha256=slabs[chosen] if chosen else [])


def compact_header(fmt,shape):
    size=shape[0]*shape[1]*2
    header=json.dumps({'lm_head.weight':dict(dtype=fmt,shape=list(shape),data_offsets=[0,size])},
                      separators=(',',':')).encode()
    return struct.pack('<Q',4088)+header.ljust(4088,b' ')


def export_head(source,report,dest):
    """Publish a standard safetensors file after a second verified pass, never replacing dest."""
    if dest.exists() or dest.is_symlink():raise FileExistsError(dest)
    fmt=report['exact_format'];shape=report['shape'];step=report['slab_rows']
    if fmt not in ('BF16','F16'):raise ValueError('no exact compact output format')
    rows,cols=shape;size=rows*cols*2
    if size!=report['compact_payload_bytes'] or (step*cols*2)%4096 or size%4096:
        raise ValueError('compact output slabs must be 4096-byte aligned')
    frame=compact_header(fmt,shape)
    whole=sha256(frame);payload=sha256()
    with NamedTemporaryFile(dir=dest.parent,prefix='.head-') as tmp, source.open('rb') as f:
        tmp.write(frame)
        for a,pin in zip(_slabs(f,shape,step,report['source_sha256']),report['slab_sha256'],strict=True):
            packed,wrong=_candidate(a,fmt)
            if wrong or sha256(packed).hexdigest()!=pin:raise ValueError('output slab differs from lossless probe')
            whole.update(packed);payload.update(packed);tmp.write(packed)
        if tmp.tell()!=4096+size or payload.hexdigest()!=report['compact_sha256']:
            raise ValueError('incomplete or changed compact output matrix')
        tmp.flush();os.fsync(tmp.fileno())
        os.link(tmp.name,dest)
    return whole.hexdigest()


if __name__=='__main__':
    import argparse
    from pathlib import Path
    from .lazy_experts import bound_bytes
    from .repaired_envelope import PACKAGE
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('full_package',type=Path)
    p.add_argument('new_report',type=Path)
    p.add_argument('--compact-file',type=Path,help='publish a new aligned safetensors file only if bit-exact')
    args=p.parse_args()
    if args.new_report.exists() or args.new_report.is_symlink():raise FileExistsError(args.new_report)
    if args.compact_file is not None and args.compact_file.resolve()==args.new_report.resolve():
        raise ValueError('report and compact file must be distinct')
    receipt=json.loads(bound_bytes(args.full_package/'receipt.json',PACKAGE,1<<20))
    source=receipt['shared']['lm_head.weight']
    file='shared/lm_head.weight.safetensors'
    if source['file']!=file or source['bytes']!=524288000:raise ValueError('wrong Mistral output head')
    report=inspect_head(args.full_package/file,source['sha256'],(32000,4096))
    if args.compact_file is not None:
        report['file_sha256']=export_head(args.full_package/file,report,args.compact_file)
    with args.new_report.open('x') as f:json.dump(dict(package=PACKAGE,**report),f,sort_keys=True,allow_nan=False)
