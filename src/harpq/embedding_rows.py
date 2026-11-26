"""Verified random access to rows in an existing single-tensor FP32 safetensors file."""
from contextlib import nullcontext
from hashlib import sha256
import json
import os
import struct

from .lazy_experts import bound_bytes


_HEADER=struct.Struct('<8sIIQ32s')
_MAGIC=b'HQEROW01'
NAME='model.embed_tokens.weight'
MISTRAL_SHAPE=(32000,4096)
MISTRAL_SOURCE='9e7a29fd47ca643a2245a6a800b2a9d9abaa074ca3a02f4ea8d15d19a9873126'
MISTRAL_INDEX='64d2ccc62d6b8b8bcd22ac6a7a8d0baa3aff7e4e27af1c0bb3f80096d57b394b'


def _geometry(shape):
    if len(shape)!=2 or any(type(n) is not int or not 1<=n<=65536 for n in shape):
        raise ValueError('invalid embedding geometry')
    return shape[0],shape[1]


def seal_rows(source,index,source_sha,shape):
    """Offline only. Hash rows and the original complete file in the same pass before publication."""
    rows,cols=_geometry(shape)
    with source.open('rb') as f:
        prefix=f.read(8)
        if len(prefix)!=8:raise ValueError('truncated embedding header')
        size,=struct.unpack('<Q',prefix)
        if not 0<size<=65536:raise ValueError('invalid embedding header size')
        raw=f.read(size)
        expected={NAME:{'dtype':'F32','shape':[rows,cols],'data_offsets':[0,rows*cols*4]}}
        if len(raw)!=size or json.loads(raw)!=expected:raise ValueError('wrong embedding tensor')
        whole=sha256(prefix+raw)
        data=bytearray(_HEADER.pack(_MAGIC,rows,cols,8+size,bytes.fromhex(source_sha)))
        for _ in range(rows):
            row=f.read(cols*4)
            if len(row)!=cols*4:raise ValueError('short embedding table')
            whole.update(row);data.extend(sha256(row).digest())
        if f.read(1) or whole.hexdigest()!=source_sha:raise ValueError('wrong original embedding file')
    with index.open('xb') as f:f.write(data)
    return sha256(data).hexdigest()


class RowStore:
    """External pin authenticates the table. No weight payload is read before a lookup."""
    def __init__(self,source,index,pin,source_sha,shape):
        self.rows,self.cols=_geometry(shape)
        data=bound_bytes(index,pin,_HEADER.size+32*self.rows)
        if len(data)!=_HEADER.size+32*self.rows:raise ValueError('invalid row index length')
        magic,rows,cols,offset,sha=_HEADER.unpack_from(data)
        if ((magic,rows,cols,sha.hex())!=(_MAGIC,self.rows,self.cols,source_sha)
                or not 8<offset<=65544):raise ValueError('wrong row index binding')
        self.source_sha=source_sha; self.hashes=memoryview(data)[_HEADER.size:]; self.offset=offset
        self.f=self._open(source)
        try:
            if os.fstat(self.f.fileno()).st_size!=offset+rows*cols*4:raise ValueError('wrong embedding size')
            if hasattr(os,'posix_fadvise'):os.posix_fadvise(self.f.fileno(),0,0,os.POSIX_FADV_RANDOM)
        except BaseException:
            self.f.close();raise
        self.payload_bytes=0

    def __enter__(self):return self
    def __exit__(self,*exc):self.f.close()

    @staticmethod
    def _open(source):return source.open('rb',buffering=0)

    def _ids(self,ids):
        if not 1<=len(ids)<=64 or any(type(i) is not int or not 0<=i<self.rows for i in ids):
            raise ValueError('expected 1..64 valid embedding IDs')
        return tuple(ids)

    def _verified(self,i,row):
        if len(row)!=self.cols*4 or sha256(row).digest()!=self.hashes[32*i:32*(i+1)]:
            raise ValueError('embedding row integrity failure')
        return row

    def gather(self,ids):
        ids=self._ids(ids)
        width=self.cols*4;batch={}
        for i in dict.fromkeys(ids):
            row=os.pread(self.f.fileno(),width,self.offset+i*width)
            self.payload_bytes+=len(row)
            batch[i]=self._verified(i,row)
        return b''.join(batch[i] for i in ids)


def generator_rows(index,model,cohort,root,*,read_limit=None,verify=False,bounded_history=False):
    if index is None:return nullcontext(None)
    if model!='mistral-repaired' or cohort:
        raise ValueError('embedding row index requires single-request repaired Mistral')
    reader=RowStore
    if read_limit is not None:
        if verify and not bounded_history:raise ValueError('cannot reuse a row-dependent prefix quote for a speculative draft')
        from .direct_embedding import DirectRows
        reader=DirectRows
    return reader(root/'shared'/(NAME+'.safetensors'),index,MISTRAL_INDEX,MISTRAL_SOURCE,MISTRAL_SHAPE)


if __name__=='__main__':
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser(description='Offline: seal existing verified Mistral embedding rows without copying weights.')
    p.add_argument('embedding',type=Path);p.add_argument('new_index',type=Path);a=p.parse_args()
    print(seal_rows(a.embedding,a.new_index,MISTRAL_SOURCE,MISTRAL_SHAPE))
