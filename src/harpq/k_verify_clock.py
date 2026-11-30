"""Exclusive diagnostic wall times. The packet header builder calls the CRC function."""


def partition(total, t):
    names = {"read","auth","crc","header","frame","host","h2d","project"}
    if set(t)!=names or type(total)!=int or total<=0 or any(type(v)!=int or v<0 for v in t.values()):
        raise ValueError("invalid K timing receipt")
    d = dict(read=t["read"],crc=t["crc"],inner_sha_header=t["header"]-t["crc"],frame_sha=t["frame"],
             body_other=t["auth"]-t["header"]-t["frame"],host=t["host"],h2d=t["h2d"],project=t["project"])
    d["other"]=total-sum(d.values())
    if min(d.values())<0:raise ValueError("overlapping K clocks")
    return d
