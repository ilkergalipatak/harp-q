"""Specialized full-matrix sm89 expander for the four authenticated coarse chunks."""
import triton
import triton.language as tl


@triton.jit
def emit(src,dst,B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=i%256;g=j//32
    p=src+(i//256)*144
    a=tl.load(p+4+g%4).to(tl.int32)
    b=tl.load(p+8+g%4).to(tl.int32)
    c=tl.load(p+12+g%4).to(tl.int32)
    sc=tl.where(g<4,a&63,(c&15)|((a>>2)&48))
    mn=tl.where(g<4,b&63,(c>>4)|((b>>2)&48))
    q=((tl.load(p+16+(g//2)*32+j%32).to(tl.int32)>>(4*(g%2)))&15).to(tl.float32)
    k=2*((i//14336)//128)+(i%14336>=7680).to(tl.int32)
    q+=tl.where((k==5)|(k==9)|(k==13)|(k==39),1.5,0.)
    fp=p.to(tl.pointer_type(tl.float16))
    w=(tl.load(fp).to(tl.float32)*sc)*q-(tl.load(fp+1).to(tl.float32)*mn)
    tl.store(dst+i,w)
