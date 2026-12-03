"""Install the framed source below the real cache and prior to native prefetch capture."""
import mmap
from unittest.mock import patch
from anchor_exact_source import ExactSource
from joint_anchor import WIRE


class Matched:
    def __init__(self,stack,b,plan,names,library):
        self.reads=[];self.copies=[];self.readers={}
        buf=stack.enter_context(mmap.mmap(-1,512<<10))
        bank=b.b;original=bank.read;upload=b._upload
        for n,i in names.items():
            root,index,source=plan[i];key,shape,heads=bank.spec[n]
            assert bank.seals[key]==source and bank.rows[key][3]=='Q4_K' and not heads and tuple(shape)==(4096,14336)
            self.readers[n]=ExactSource(root,'full',stack,index=index,wire=source,library=library,buffer=buf)
        def read(n):
            if n not in self.readers:return original(n)
            assert n not in b.ram.values and n not in b.cache.values
            host,op=self.readers[n].fill(bank.buf)
            assert host.nbytes==WIRE
            self.reads.append(dict(op,layer=names[n]))
            # The existing loan checks object identity before allowing the native H2D.
            return memoryview(bank.buf)[:WIRE]
        def send(n):
            dev=upload(n)
            if n in self.readers:
                assert dev.is_cuda and dev.nbytes==WIRE
                self.copies.append([names[n],dev.nbytes])
            return dev
        stack.enter_context(patch.object(bank,'read',read))
        stack.enter_context(patch.object(b,'_upload',send))

    def capture(self,b,names,plan,tiers):
        from hashlib import sha256
        items={}
        for (n,i),tier in zip(names.items(),tiers,strict=True):
            on_gpu=b.cache.values.get(n);on_host=b.ram.values.get(n)
            assert (on_gpu is not None)==(tier=='gpu') and (on_host is not None)==(tier=='host')
            if on_gpu is not None:
                assert on_gpu.is_cuda and on_gpu.is_contiguous() and on_gpu.nbytes==WIRE
                items[i]=['gpu',on_gpu.data_ptr(),on_gpu.nbytes]
            elif on_host is not None:
                assert type(on_host)==bytes and len(on_host)==WIRE and sha256(on_host).hexdigest()==plan[i][2]
                items[i]=['host',id(on_host),len(on_host)]
            else:items[i]=['transient',None,0]
        reads,copies=self.reads[:],self.copies[:]
        self.reads.clear();self.copies.clear()
        return dict(reads=reads,copies=copies,owned=items)
