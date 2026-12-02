"""Fixed tile-local signed orthogonal basis for V4 up; output row IDs do not change."""
from hashlib import sha256
from struct import pack
import numpy as np
from .integrity import crc32c
from .v4_prefix import BOOK


def pattern(layer):
    if type(layer)!=int or not 0<=layer<32:raise ValueError('bad rotation layer')
    return sha256(f'harpq-rot-up-v1:{layer}'.encode('ascii')).digest()[:16]


def signs(layer):
    return 2*np.unpackbits(np.frombuffer(pattern(layer),'u1'),bitorder='little').astype('f8')-1


def hadamard():
    h=np.ones((1,1),'f8')
    for _ in range(7):h=np.block([[h,h],[h,-h]])
    return h/np.sqrt(128)


def descriptor():
    b=b'HQRUP001'+bytes.fromhex(BOOK)+b''.join(pattern(i) for i in range(32))
    return (b+pack('<I',crc32c(b))).ljust(4096,b'\0')


def open_descriptor(raw):
    if raw!=descriptor():raise ValueError('wrong rotation descriptor/padding')
    return np.stack([signs(i) for i in range(32)])
