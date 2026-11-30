"""Exact repeat reads of previously authenticated HQKA stages, within one immutable model."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

from .k_resident import StageReader

CHUNK = 1 << 20


def _hash(view):
    return sha256(view).digest()


class WitnessReader(StageReader):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.eligible=frozenset()
        self.records={}
        self.pool=ThreadPoolExecutor(max_workers=4,thread_name_prefix="hqka-sha")
        self.checked=self.checked_bytes=self.digest_bytes=0

    def select(self,names):
        if self.records or not set(names)<=self.index.keys():raise ValueError("invalid witness inventory")
        self.eligible=frozenset(names)

    def _chunks(self,raw):
        # The single reader owns the aligned buffer. Join all reads before reusing it.
        pieces=(raw[i:i+CHUNK] for i in range(0,len(raw),CHUNK))
        return b"".join(self.pool.map(_hash,pieces))

    def first(self,name,i,size,raw,parent):
        return super().verify(name,i,size,raw,parent)

    def _binding(self,name,i,size,raw,parent):
        m=self.index[name]
        return (parent,m['sha'][i],m['kind'],tuple(m['shape']),size,len(raw))

    def _remember(self,key,binding,digest,raw):
        fingerprints=self._chunks(raw)
        self.records[key]=(binding,digest,fingerprints)
        self.digest_bytes+=len(fingerprints)

    def verify(self,name,i,size,raw,parent):
        if name not in self.eligible:return self.first(name,i,size,raw,parent)
        key=(name,i);binding=self._binding(name,i,size,raw,parent)
        prev=self.records.get(key)
        if prev is None:
            body,digest=self.first(name,i,size,raw,parent)
            self._remember(key,binding,digest,raw)
            return body,digest
        old,digest,fingerprints=prev
        if old!=binding or self._chunks(raw)!=fingerprints:
            raise ValueError("previously authenticated K frame, location or dependency changed")
        self.checked+=1;self.checked_bytes+=len(raw)
        return bytes(raw[4096:4096+size]),digest

    def stats(self):
        return dict(admitted=len(self.records),digest_bytes=self.digest_bytes,checked=self.checked,
                    checked_bytes=self.checked_bytes)

    def close(self):
        self.pool.shutdown(wait=True)

    def __enter__(self):return self

    def __exit__(self,*exc):self.close()
