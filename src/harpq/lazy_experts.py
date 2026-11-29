"""A bounded LRU (two sessions by default) over independently verified v2 experts."""
from collections import OrderedDict
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
import re
from threading import get_ident


def bound_bytes(path, digest, limit):
    with path.open('rb') as f: data=f.read(limit+1)
    if len(data)>limit or sha256(data).hexdigest()!=digest:
        raise ValueError(f'unexpected size or SHA-256 for {path.name}')
    return data


class LazyExperts:
    """Bundle preparation is offline. Construction touches only the pinned catalog.

    open_session must use the ordinary verifying native reader. No expert path check
    is allowed until a nonempty projection requests one of its matrices.
    """
    def __init__(self,root,digest,device,open_session,*,capacity=2):
        if type(capacity) is not int or not 2<=capacity<=8:raise ValueError('expected 2..8 expert seats')
        self.capacity=capacity
        self.root=Path(root)
        doc=json.loads(bound_bytes(self.root/'expert-set.json',digest,65536))
        if set(doc)!={'version','experts'} or type(doc['version']) is not int or doc['version']!=1 or len(doc['experts'])!=8:
            raise ValueError('unexpected expert set')
        self.by_matrix={};self.digests=[]
        for i,entry in enumerate(doc['experts']):
            names=entry['matrices'];h=entry['manifest_sha256']
            if (set(entry)!={'matrices','manifest_sha256'} or not re.fullmatch('[0-9a-f]{64}',h)
                    or not isinstance(names,list) or len(names)!=3):
                raise ValueError('unexpected expert entry')
            for n in names:
                if not isinstance(n,str) or not n or n in self.by_matrix:raise ValueError('duplicate or invalid matrix')
                self.by_matrix[n]=i
            self.digests.append(h)
        self.device=device;self._open=open_session;self._live=OrderedDict()
        self.opens=[0]*8;self.owner=get_ident();self.closed=False;self._protected=None

    @contextmanager
    def protect_current(self,ids):
        """Do not evict an expert selected by this single token. Never opens one."""
        if self.closed or get_ident()!=self.owner or self._protected is not None:
            raise RuntimeError('closed, foreign or nested expert reservation')
        if not isinstance(ids,(list,tuple)) or len(ids)!=2 or any(type(i) is not int or not 0<=i<8 for i in ids) or ids[0]==ids[1]:
            raise ValueError('expected two distinct current expert IDs')
        self._protected=frozenset(ids)
        try:yield
        finally:self._protected=None

    def _session(self,name):
        if self.closed or get_ident()!=self.owner:raise RuntimeError('closed or foreign expert session')
        if name not in self.by_matrix:raise ValueError('unknown expert matrix')
        i=self.by_matrix[name]
        if self._protected is not None and i not in self._protected:
            raise ValueError('nonselected expert in guarded route')
        if i not in self._live:
            path=self.root/f'expert-{i}';manifest=path/'manifest.json'
            bound_bytes(manifest,self.digests[i],16<<20)
            if len(self._live)==self.capacity:
                victim=next(v for v in self._live if self._protected is None or v not in self._protected)
                self._live.pop(victim).close()
            session=self._open(path)
            try:bound_bytes(manifest,self.digests[i],16<<20)
            except BaseException:
                session.close()
                raise
            self._live[i]=session;self.opens[i]+=1
        self._live.move_to_end(i)
        return self._live[i]

    def project(self,name,*args):return self._session(name).project(name,*args)
    def project_rows(self,name,*args):return self._session(name).project_rows(name,*args)

    def close(self):
        if get_ident()!=self.owner:raise RuntimeError('foreign expert session')
        while self._live:self._live.popitem()[1].close()
        self.closed=True

    def __enter__(self):return self
    def __exit__(self,*_):self.close()
