"""Exercise real down-projection direct reads and original SHA, without modifying a pack."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import mmap
import os
from pathlib import Path
from down_loan import DownLoan
from harpq.integrity import sha256_file as H
from harpq.mistral_gguf_control import layout
from thin_common import extents,checked_read
from thin_common_bank import INDEX,SEALS


def run(cold=False):
    root=Path(os.environ['TWIN']);index=root/'common.json';sp=Path(os.environ['DTH'])/'common-seals.json'
    assert H(index)==INDEX and H(sp)==SEALS
    m=json.loads(index.read_bytes());seals=json.loads(sp.read_bytes())
    epoch,layer=(0,0) if cold else (1,23)
    name=f'model.layers.{layer}.mlp.down_proj';wire=layout()[name][0];off,n=extents(m['rows'],m['size'])[wire]
    assert n==(48168960 if cold else 33030144)
    key=(epoch,layer,name,off,n,seals[wire],32*epoch+layer);out={}
    for early in (False,True):
        for case in ('healthy','short','digest','stale','intervene','substitute','release'):
            io=[];errors=[];uploaded=0
            with ExitStack() as ctx:
                fd=os.open(root/'common.pack',os.O_RDONLY|os.O_NOFOLLOW|os.O_DIRECT);ctx.callback(os.close,fd)
                scratch=ctx.enter_context(mmap.mmap(-1,n));pool=ctx.enter_context(ThreadPoolExecutor(1))
                def fetch(k):
                    def direct(at,v):
                        size=os.preadv(fd,[v],os.fstat(fd).st_size if case=='short' else at)
                        if cold and case=='digest':v[0]^=1  # corrupt scratch, never the file
                        io.append(size);return size
                    v=checked_read(direct,scratch,(k[3],k[4]),'0'*64 if not cold and case=='digest' else k[5])
                    return memoryview(b'x') if case=='substitute' else v
                if cold:
                    from down_loan import ColdDownLoan
                    q=ColdDownLoan(pool.submit,fetch,scratch,early,epoch)
                else:q=DownLoan(pool.submit,fetch,scratch,early)
                try:
                    q.open(key)
                    if case=='intervene':q.idle()
                    v=q.borrow(key if case!='stale' else (2,*key[1:]))
                    assert v.obj is scratch and v.nbytes==n
                    if case=='release':q.release((2,*key[1:]))
                    uploaded=v.nbytes  # admission marker only; actual DMA is checked in GPU witnesses
                    q.release(key);q.idle()
                except (ValueError,OSError) as exc:errors.append(str(exc))
                finally:q.abort()
                assert q.future is q.key is q.view is None
            expected={'short':'short direct common read','digest':'corrupt common extent','stale':'stale or duplicate common loan',
                'intervene':'common scratch unavailable','substitute':'wrong common read buffer or size','release':'unowned common release'}
            assert errors==([] if case=='healthy' else [expected[case]]) and uploaded==(n if case=='healthy' else 0)
            assert io==([] if not early and case in ('stale','intervene') else [0 if case=='short' else n])
            out[f'{int(early)}.{case}']=dict(io=io,admitted=uploaded,errors=errors)
    return out


if __name__=='__main__':
    import sys
    if not __debug__:raise RuntimeError('evidence requires assertions')
    if sys.argv[1:] not in ([],['--cold']):raise ValueError('unknown fault suite')
    print(json.dumps(run(bool(sys.argv[1:])),sort_keys=True))
