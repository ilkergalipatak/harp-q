// Read just the four base digits needed by this FMA lane. No reconstructed weight buffer.
__device__ __constant__ unsigned char mb1_pairs[28]={
  3,5,6,9,10,12,17,18,20,24,33,34,36,40,48,65,66,68,72,80,96,129,130,132,136,144,160,192};
__device__ unsigned mb1_spread(unsigned x) {
  x=(x|(x<<2))&0x33;return (x|(x<<1))&0x55;
}
__device__ unsigned mb1_word(const unsigned char* data,size_t bytes,size_t weights,size_t word) {
  const size_t oct=word/2, s=oct/128;const unsigned g=(oct/32)%4,lane=oct%32;
  const auto* signs=data+4+weights/64;
  const auto* desc=signs+weights/8;
  const auto* d=desc+40*s;const auto* ab=reinterpret_cast<const unsigned*>(d+8+8*g);
  const unsigned a=ab[0],b=ab[1],prev=(1u<<lane)-1;
  unsigned tag=((a>>lane)&1)|(((b>>lane)&1)<<1),mag=0;
  if(tag) {
    const unsigned bit=3*__popc(a&prev)+5*__popc(b&prev);
    size_t at=size_t(4)+weights/64+weights/8+40*(weights/1024)+
      *reinterpret_cast<const unsigned*>(d)+d[4+g]+bit/8;
    if(at+1>=bytes)return 256; // Admission also checks all descriptor and wire bytes on host.
    unsigned v=(unsigned(data[at])|(unsigned(data[at+1])<<8))>>(bit&7);
    if(tag==1)mag=1u<<(v&7);
    else if(tag==2){v&=31;if(v>=28)return 256;mag=mb1_pairs[v];}
    else mag=v&255;
  }
  const unsigned sh=4*(word&1);
  return mb1_spread((mag>>sh)&15)|(mb1_spread((signs[oct]>>sh)&15)<<1);
}
