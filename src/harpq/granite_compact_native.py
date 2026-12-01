"""Native fixed-width deployment view of an already enrolled HQGC0001 release."""
from struct import pack
from .granite_compact_pair import lengths,link


def record_bytes(layer,expert,rows):
    parent='00'*32;result=bytearray()
    for s,r in zip(range(4),rows,strict=True):
        if r['parent']!=parent or r['link']!=link(layer,expert,s,r['crc'],parent,r['sha']):
            raise ValueError('invalid native catalog ancestry')
        result.extend(pack('<I32s32s',r['crc'],bytes.fromhex(r['sha']),bytes.fromhex(r['link'])))
        parent=r['link']
    return bytes(result)


def file_extent(held,want):
    if held not in (0,3) or want not in range(1,5) or want<held:raise ValueError('unsupported resident prefix')
    if held==want:return 0,0
    return sum(sum(lengths(i)) for i in range(held)),sum(sum(lengths(i)) for i in range(held,want))
