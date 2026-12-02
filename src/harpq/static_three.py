"""Nonprogressive three-bit comparator for native Mistral Q4_K gate/up."""
import numpy as np

ROLE_BYTES = 229376
PAIR_BYTES = 2*ROLE_BYTES


def price(manifest_size):
    if type(manifest_size)!=int or manifest_size<=0:
        raise ValueError("need the actual nonempty manifest size")
    sizes=(3584*PAIR_BYTES,3584*36,manifest_size)
    return sum(sizes),sum((n+4095)//4096*4096 for n in sizes)


def encode_role(blocks):
    b=np.asarray(blocks)
    if b.dtype!=np.uint8 or b.shape!=(2048,144):
        raise ValueError("expected 128 rows of native Q4_K blocks")
    q=((b[:,16:].reshape(-1,4,1,32)>>np.array([0,4],"u1").reshape(1,1,2,1))&15).ravel()
    planes=np.stack([np.packbits((q & (1<<k))!=0,bitorder="little") for k in (1,2,3)])
    body=b[:,:16].tobytes()+planes.tobytes()
    if not np.array_equal(code3(body),q>>1):
        raise ValueError("bit-plane roundtrip failed")
    return body


def code3(body):
    if len(body)!=ROLE_BYTES:
        raise ValueError("wrong three-bit stripe length")
    bits=np.unpackbits(np.frombuffer(body,"u1",offset=32768).reshape(3,-1),axis=1,bitorder="little")
    return bits[0]+2*bits[1]+4*bits[2]
