"""HQROLE02: same payload bytes as HQRPAIR1; authenticate just the bought role."""
from hashlib import sha256
import os
from struct import Struct

from .integrity import crc32c
from .recoverable_pairs import CHILD, PARENT

EXTENT = CHILD//2
INDEX = Struct("<I32sI32sI32s")


def _bound(parent_digest,role,data):
    h = sha256(parent_digest + bytes([role]))
    h.update(data)
    return h.digest()


def role_record(parent, gate_child, up_child, *, crc=crc32c):
    if len(parent)!=PARENT or len(gate_child)!=EXTENT or len(up_child)!=EXTENT:
        raise ValueError("wrong role geometry")
    h = sha256(parent).digest()
    return INDEX.pack(crc(parent),h,crc(gate_child),_bound(h,0,gate_child),
                      crc(up_child),_bound(h,1,up_child))


def verified_parent(record,parent,*,crc=crc32c):
    if len(record)!=INDEX.size or len(parent)!=PARENT:
        raise ValueError("invalid parent/index geometry")
    pc,ph,*_ = INDEX.unpack(record)
    if crc(parent)!=pc or sha256(parent).digest()!=ph:
        raise ValueError("invalid parent")
    return ph


def read_child(fd,pair,role,record,parent_digest,*,crc=crc32c):
    """Requires a verified index and a digest returned by verified_parent."""
    if (type(pair)!=int or not 0<=pair<3584 or type(role)!=int or role not in (0,1)
            or len(record)!=INDEX.size):
        raise ValueError("invalid role coordinate")
    _,ph,gc,gh,uc,uh = INDEX.unpack(record)
    if ph!=parent_digest:
        raise ValueError("wrong dependency")
    data = os.pread(fd,EXTENT,(2*pair+role)*EXTENT)
    if len(data)!=EXTENT or crc(data)!=(gc,uc)[role] or _bound(ph,role,data)!=(gh,uh)[role]:
        raise ValueError("invalid role child")
    return data
