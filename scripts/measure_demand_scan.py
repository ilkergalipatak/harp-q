"""Control: cold full-pack SHA with Linux OpenSSL (not model opening, TTFT or inference)."""
import argparse
import hashlib
from pathlib import Path
import ssl
import time
from budget_scope import cgroup,cold_private,read_bytes,save
from audit_memory_envelope import bound,read
from harpq.repaired_envelope import PACKAGE


def run(a):
    cg=cgroup(a.host);full=a.root/'fixtures/full';w=full/'weights'
    receipt=read(bound(full/'receipt.json',PACKAGE))
    manifest=read(bound(w/'manifest.json',receipt['manifest_sha256']))
    files=[w/p['name'] for p in manifest['packs']]
    pages=cold_private(a.root,files);total=0
    # Match the eager native scanner's 64 KiB read size; no packet decoding or model setup.
    if type(hashlib.sha256()).__module__!='_hashlib':raise ValueError('OpenSSL-backed SHA required')
    before=read_bytes();start=time.monotonic_ns()
    for p,f in zip(manifest['packs'],files,strict=True):
        digest=hashlib.sha256();n=0
        with f.open('rb',buffering=0) as s:
            while chunk:=s.read(65536):digest.update(chunk);n+=len(chunk)
        if n!=p['size'] or digest.hexdigest()!=p['sha256']:raise ValueError('pack mismatch')
        total+=n
    ns=time.monotonic_ns()-start;io=read_bytes()-before
    if total!=7591690240 or io<total:raise ValueError('incomplete cold scan')
    save(a.out,dict(ns=ns,block_bytes=io,pack_bytes=total,host_gib=a.host,pages=pages,openssl=ssl.OPENSSL_VERSION,
                    receipt=PACKAGE,cgroup=cg.name))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--host',type=int,choices=(2,4),required=True)
    run(p.parse_args())
