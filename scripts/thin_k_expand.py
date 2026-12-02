"""Expand a single native common-bank Q4_K/Q6_K extent into an existing GPU view."""
import triton
import triton.language as tl


@triton.jit
def emit(src, dst, COLS:tl.constexpr, SIX:tl.constexpr, ROTARY:tl.constexpr, B:tl.constexpr):
    i=tl.program_id(0)*B+tl.arange(0,B)
    j=i%256
    lane=j%32
    if SIX:
        p=src+(i//256)*210
        half=j//128
        g=(j%128)//32
        lo=(tl.load(p+half*64+(g%2)*32+lane).to(tl.int32) >> (4*(g//2)))&15
        hi=(tl.load(p+128+half*32+lane).to(tl.int32) >> (2*g))&3
        scale=tl.load((p+192+j//16).to(tl.pointer_type(tl.int8))).to(tl.float32)
        d=tl.load((p+208).to(tl.pointer_type(tl.float16))).to(tl.float32)
        w=(d*scale)*(16*hi+lo-32)
    else:
        p=src+(i//256)*144
        g=j//32
        a=tl.load(p+4+g%4).to(tl.int32)
        b=tl.load(p+8+g%4).to(tl.int32)
        c=tl.load(p+12+g%4).to(tl.int32)
        sc=tl.where(g<4,a&63,(c&15)|((a>>2)&48))
        mn=tl.where(g<4,b&63,(c>>4)|((b>>2)&48))
        q=(tl.load(p+16+(g//2)*32+lane).to(tl.int32)>>(4*(g%2)))&15
        fp=p.to(tl.pointer_type(tl.float16))
        w=(tl.load(fp).to(tl.float32)*sc)*q-(tl.load(fp+1).to(tl.float32)*mn)
    if ROTARY:
        row=i//COLS
        out=((row//128)*128+(row%2)*64+(row%128)//2)*COLS+i%COLS
    else:
        out=i
    tl.store(dst+out,w)
