"""One-shot, page-aligned input-row admission on an unmodified safetensors source."""
import mmap
import os
import sys

from .embedding_rows import RowStore


def row_spans(ids,offset,width):
    spans=[]
    for i in sorted(set(ids)):
        start=offset+i*width
        lo=start//4096*4096;hi=(start+width+4095)//4096*4096
        if spans and lo<=spans[-1][1]:spans[-1]=(spans[-1][0],hi)
        else:spans.append((lo,hi))
    return tuple(spans)


class RowRequest:
    def __init__(self,store,ids):
        self.store=store;self.ids=ids
        self.spans=row_spans(ids,store.offset,store.cols*4)
        self.quote=sum(b-a for a,b in self.spans)
        self.charged=0;self.returned=0;self.finished=False;self.used=False

    def __enter__(self):
        if self.used or self.store._active is not None:raise RuntimeError('overlapping or reused row request')
        self.used=True;self.store._active=self
        return self

    def __exit__(self,exc,*_):
        self.store._active=None
        if exc is None and not self.finished:raise RuntimeError('authorized row gather did not complete')


class DirectRows(RowStore):
    _active=None

    @staticmethod
    def _open(source):
        if sys.platform!='linux' or not hasattr(os,'O_DIRECT') or not hasattr(os,'preadv') or mmap.PAGESIZE%4096:
            raise OSError('direct embedding requires Linux O_DIRECT, preadv and aligned mmap')
        return open(source,'rb',buffering=0,opener=lambda path,flags:os.open(path,flags|os.O_DIRECT))

    @staticmethod
    def _read(fd,buf,start):return os.preadv(fd,[buf],start)

    def request(self,ids):return RowRequest(self,self._ids(ids))

    def gather(self,ids):
        ticket=self._active
        if ticket is None or ticket.charged:raise RuntimeError('no unused row reservation')
        if self._ids(ids)!=ticket.ids:raise ValueError('token IDs differ from reserved rows')
        width=self.cols*4;end=self.offset+self.rows*width;rows={};unique=sorted(set(ids))
        for lo,hi in ticket.spans:
            size=hi-lo
            with mmap.mmap(-1,size) as buf:
                ticket.charged+=size  # Includes rounded EOF padding, even for a short/failed read.
                n=self._read(self.f.fileno(),buf,lo);ticket.returned+=n
                if n!=min(hi,end)-lo:raise OSError('unexpected short direct embedding read')
                for i in unique:
                    pos=self.offset+i*width-lo
                    if 0<=pos and pos+width<=n:
                        rows[i]=self._verified(i,buf[pos:pos+width])
                        self.payload_bytes+=width
        result=b''.join(rows[i] for i in ids)
        ticket.finished=True
        return result
