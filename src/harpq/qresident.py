"""Demand-read raw BF16 rows from the immutable HQRA shared package."""
from hashlib import sha256
import mmap
import os
import stat

NAME="model.embed_tokens.weight"
PARENT="0a542d704d6b576b9c0c4be5301b2f25fc710d583f2889918b2cf5cf7ed7d952"
INDEX="13c88ee7a28f5cd93cc3c8b650582cd96369aaf541c2fb63bf2378b73089d92d"
ROWS,WIDTH=32000,8192
ARMS=(("small","full","sparse"),("small","row","sparse"),("small","row","scan"),
      ("large","row","scan"),("large","row","sparse"),("large","full","sparse"))

def catalog(f,rows,width,parent):
    if min(rows,width)<1:raise ValueError("empty table")
    whole=sha256();parts=bytearray()
    for _ in range(rows):
        body=f.read(width)
        if len(body)!=width:raise ValueError("short row")
        whole.update(body);parts.extend(sha256(body).digest())
    if f.read(1) or whole.hexdigest()!=parent:raise ValueError("wrong BF16 parent")
    return bytes(parts)

def verify_row(table,idx,body,width):
    if (type(idx)!=int or len(table)%32 or not 0<=idx<len(table)//32 or len(body)!=width
            or sha256(body).digest()!=table[idx*32:(idx+1)*32]):
        raise ValueError("wrong BF16 row")
    return body

def capacity(budget,placement):
    if budget not in ("small","large") or placement not in ("full","row"):
        raise ValueError("unknown residency arm")
    core,cap={"small":(512,1728),"large":(2048,3264)}[budget]
    # Leave four MiB of the freed 500 MiB unused for row/cast/allocator slack.
    return (core+496*(placement=="row"))<<20,2048<<20,cap<<20

def check_memory(rec,budget,placement):
    gpu,ram,cap=capacity(budget,placement);events=rec["memory_events"]
    if not (rec["gpu_allocator_cap"]==cap and
            0<rec["pool"]["gpu"]<=gpu and 0<rec["pool"]["ram"]<=ram and
            0<rec["gpu_allocated_peak"]<=rec["peak_reserved"]<=cap and
            rec["pool"]["ram"]<=rec["host_peak"]<=rec["host_cap"]==4<<30 and
            rec["swap_cap"]==0 and events.get("oom")==events.get("oom_kill")==0):
        raise ValueError("missing or violated memory envelope")

class DirectRow:
    def __init__(self,path,table):
        if len(table)!=32*ROWS:raise ValueError("incomplete row index")
        self.table=table;self.bytes=0;self.buf=mmap.mmap(-1,WIDTH)
        self.fd=os.open(path,os.O_RDONLY|os.O_DIRECT|os.O_NOFOLLOW)
        info=os.fstat(self.fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size!=ROWS*WIDTH:
            self.close();raise ValueError("invalid BF16 source")

    def read(self,idx):
        if type(idx)!=int or not 0<=idx<ROWS:raise ValueError("invalid token ID")
        n=os.preadv(self.fd,[self.buf],idx*WIDTH);self.bytes+=n
        if n!=WIDTH:raise OSError("short direct row")
        return verify_row(self.table,idx,self.buf[:],WIDTH)

    def close(self):
        os.close(self.fd);self.buf.close()
