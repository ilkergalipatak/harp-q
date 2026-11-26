"""Attach existing v2 physical-packet digests to a pinned Mixtral block, without opening idle experts."""
import hashlib
import json
import re
import shutil
from pathlib import Path

from .chunk_container import ChunkedContainerReader
from .lazy_experts import bound_bytes


GROUPS=('attention',*(f'experts/expert-{i}' for i in range(8)))


def _digest(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def group_options(root,receipt,mode,pin):
    """Read only the external index. Group manifest/table checks happen at native session open."""
    root=Path(root)
    authenticated=mode in ('demand','demand-stage')
    if mode not in ('stage','extent','demand','demand-stage') or not _digest(receipt) or (
            (pin is not None)!=authenticated):
        raise ValueError('invalid MoE opening policy or receipt')
    pins={}
    if authenticated:
        doc=json.loads(bound_bytes(root/'demand-set.json',pin,65536))
        if (set(doc)!={'version','receipt','groups'} or type(doc['version']) is not int or
                doc['version']!=1 or doc['receipt']!=receipt or not isinstance(doc['groups'],dict)
                or set(doc['groups'])!=set(GROUPS) or not all(map(_digest,doc['groups'].values()))):
            raise ValueError('invalid demand set or receipt binding')
        pins=doc['groups']
    def options(path):
        group=Path(path).relative_to(root).as_posix()
        if group not in GROUPS:raise ValueError('unknown group')
        settings=dict(reuse_stage_source=True)
        if mode in ('extent','demand'):settings['extent_reads']=True
        if authenticated:settings['trusted_demand_sha256']=pins[group]
        return settings
    return options


def seal_groups(root,receipt):
    """Offline only: exclusive, immutable private package copy. Never reseal during inference."""
    root=Path(root)
    r=json.loads(bound_bytes(root/'receipt.json',receipt,65536))
    cat=json.loads(bound_bytes(root/'experts/expert-set.json',r['catalog'],65536))
    if type(cat['version']) is not int or cat['version']!=1 or len(cat['experts'])!=8:
        raise ValueError('invalid expert catalog')
    hashes=[r['attention'],*(v['manifest_sha256'] for v in cat['experts'])]
    index=root/'demand-set.json'
    if index.exists() or any((root/g/'demand.sha256').exists() for g in GROUPS):
        raise FileExistsError('seal only a fresh private copy without sidecars')
    tables={}
    for group,h in zip(GROUPS,hashes,strict=True):
        with ChunkedContainerReader(root/group) as reader:tables[group]=reader.build_demand_table(h)
    pins={}
    for group,data in tables.items():
        with (root/group/'demand.sha256').open('xb') as f:f.write(data)
        pins[group]=hashlib.sha256(data).hexdigest()
    payload=json.dumps(dict(version=1,receipt=receipt,groups=pins),sort_keys=True,separators=(',',':')).encode()
    with index.open('xb') as f:f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def probe_view(source,target,expert,omit):
    """Diagnostic-only independent copy; no other expert, attention weights or hard links."""
    if type(expert) is not int or not 0<=expert<8 or not set(omit)<={'base.pack','refine-1.pack'}:
        raise ValueError('invalid negative control')
    target.mkdir(mode=0o700)
    (target/'experts').mkdir()
    for f in ('demand-set.json','experts/expert-set.json'):shutil.copyfile(source/f,target/f)
    group=GROUPS[1+expert]
    shutil.copytree(source/group,target/group,ignore=lambda *_:omit)
