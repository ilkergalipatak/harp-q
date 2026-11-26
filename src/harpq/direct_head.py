"""A verified, single-forward output head. Opening reads only the aligned header."""
from contextlib import nullcontext
from hashlib import sha256
import json
import mmap
import os

from .direct_embedding import DirectRows
from .lazy_experts import bound_bytes
from .output_head import compact_header
from .repaired_envelope import DEMAND_TABLE,PACKAGE

MISTRAL_HEAD_PROBE='57813f1d0bc9b23eaee063caf94ddbe0cea3f738e16779ac521a82e9630fc192'
MISTRAL_HEAD_SOURCE='924eba51c84a2d99171d10e864f96a53e6c93bb5c40e7b038f02ffe0e07b9c51'


class HeadRequest:
    def __init__(self,store):
        self.store=store;self.quote=store.size
        self.charged=self.returned=self.verified=0
        self.used=self.finished=False

    def __enter__(self):
        if self.used or self.store.active is not None:raise RuntimeError('overlapping or reused head request')
        self.used=True;self.store.active=self
        return self

    def __exit__(self,exc,*_):
        self.store.active=None
        if exc is None and not self.finished:raise RuntimeError('incomplete output head')


class DirectHead:
    _open=staticmethod(DirectRows._open)
    _read=staticmethod(DirectRows._read)

    def __init__(self,path,report):
        self.rows,self.cols=report['shape'];self.step=report['slab_rows']
        self.size=self.rows*self.cols*2;self.slab_bytes=self.step*self.cols*2
        self.hashes=report['slab_sha256'];self.source_sha=report['source_sha256']
        if (report['exact_format']!='BF16' or not 0<self.step<=128 or not 0<self.cols<=65536
                or not 0<self.rows<=65536 or self.rows%self.step or self.slab_bytes%4096
                or self.size!=report['compact_payload_bytes'] or len(self.hashes)!=self.rows//self.step):
            raise ValueError('unsupported direct output head geometry')
        self.active=None
        self.f=self._open(path)
        try:
            with mmap.mmap(-1,4096) as page:
                if (os.fstat(self.f.fileno()).st_size!=4096+self.size or self._read(self.f.fileno(),page,0)!=4096
                        or page[:]!=compact_header('BF16',(self.rows,self.cols))):
                    raise ValueError('output head header or file size mismatch')
        except BaseException:
            self.f.close();raise

    def __enter__(self):return self
    def __exit__(self,*_):self.f.close()
    def request(self):return HeadRequest(self)

    def consume(self,accept):
        """accept must consume the borrowed writable slab synchronously; it is reused."""
        ticket=self.active
        if ticket is None or ticket.charged:raise RuntimeError('no unused output head reservation')
        with mmap.mmap(-1,self.slab_bytes) as buf:
            for i,digest in enumerate(self.hashes):
                ticket.charged+=self.slab_bytes
                n=self._read(self.f.fileno(),buf,4096+i*self.slab_bytes);ticket.returned+=n
                if n!=self.slab_bytes:raise OSError('short output head read')
                if sha256(buf).hexdigest()!=digest:raise ValueError('output head slab integrity failure')
                ticket.verified+=1
                accept(i*self.step,buf)
        ticket.finished=True


def check_head_profile(a,cohort,*,bounded_history=False):
    if (a.model!='mistral-repaired' or cohort or (getattr(a,'history_verify',False) and not bounded_history)
            or not getattr(a,'embedding_row_index',None) or not getattr(a,'extent_reads',False)
            or getattr(a,'trusted_demand_sha256',None)!=DEMAND_TABLE or a.aligned_read_budget_bytes is None
            or not a.eligible_prefixes):
        raise ValueError('direct head requires single-request repaired Mistral, sealed rows and extents, '
                         'an explicit joint budget and no speculative decoding')


def generator_head(directory):
    if directory is None:return nullcontext(None)
    r=json.loads(bound_bytes(directory/'probe.json',MISTRAL_HEAD_PROBE,32768))
    if (r['package'],r['source_sha256'],r['shape'],r['slab_rows'])!=(PACKAGE,MISTRAL_HEAD_SOURCE,[32000,4096],128):
        raise ValueError('wrong sealed Mistral output head')
    return DirectHead(directory/'head.safetensors',r)
