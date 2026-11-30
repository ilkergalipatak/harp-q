"""Frozen Marian single-token decode protocol. No references in free-running inputs."""
import math

def blind_rows(rows):
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("empty panel or duplicate segment")
    return [dict(id=r["id"], src=list(r["src"])) for r in rows]


def cap(source_tokens):
    if not 1 <= source_tokens <= 512:
        raise ValueError("invalid source length")
    return min(511, max(32, 2*source_tokens + 16))


def free_decode(step, start, eos, limit):
    if limit < 1:
        raise ValueError("invalid output limit")
    ids, token = [], start
    for _ in range(limit):
        token = step(token)
        ids.append(token)
        if token == eos:
            return ids, False
    return ids, True


def validate_row(ref,r,arm):
    ids = r["ids"]
    teacher, physical = arm=="teacher-stream", arm in ("stream","teacher-stream")
    if (r["id"]!=ref["id"] or not ids or type(r["capped"])!=bool
            or any(type(i)!=int or not 0<=i<58101 for i in ids)):
        raise ValueError("wrong segment or invalid ids")
    if teacher:
        if (len(ids)!=len(ref["tgt"]) or len(r["loss"])!=len(ids) or r["capped"]
                or any(not math.isfinite(x) or x<0 for x in r["loss"])):
            raise ValueError("invalid teacher results")
    elif (0 in ids[:-1] or r["capped"]!=(ids[-1]!=0) or len(ids)>cap(len(ref["src"]))
          or (r["capped"] and len(ids)!=cap(len(ref["src"])))):
        raise ValueError("invalid EOS or cap")
    if physical or arm=="dynamic":
        bands=bytes.fromhex(r["bands"])
        if len(bands)!=6*len(ids) or max(bands)>=8:
            raise ValueError("invalid dynamic band witness")
    if physical and r["file_h2d"] != [len(ids)*245760,len(ids)*196608]:
        raise ValueError("unexpected measured read or transfer")
