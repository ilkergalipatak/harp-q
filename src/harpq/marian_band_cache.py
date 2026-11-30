"""Independent stack-distance forecast for sentence-local packed Marian W6 bands."""
from hashlib import sha256
from struct import Struct

LAYERS = 6
BANDS = 8
CODE = 32768
FRAME_PAIR = 40960
CAPS = {"zero": (0, 0), "narrow": (1, 2), "wide": (2, 4)}
FILE, RAM, GPU, MISSING = range(4)


def sources(bands: bytes, gpu_slots: int, host_slots: int) -> bytes:
    """One sentence, time-major; a fresh history in every layer at entry."""
    if (type(bands) is not bytes or not bands or len(bands) % LAYERS
            or max(bands) >= BANDS or type(gpu_slots) is not int or type(host_slots) is not int
            or (gpu_slots, host_slots) not in CAPS.values()):
        raise ValueError("invalid band trace or unregistered residence budget")
    last = [[-1]*BANDS for _ in range(LAYERS)]
    result = bytearray()
    for i, b in enumerate(bands):
        h = last[i % LAYERS]
        # Number of distinct intervening keys, not number of intervening tokens.
        distance = BANDS if h[b] == -1 else sum(t > h[b] for t in h)
        result.append(GPU if distance < gpu_slots else RAM if distance < host_slots else FILE)
        h[b] = i
    return bytes(result)


def traffic(events: bytes) -> dict:
    if type(events) is not bytes or not events or max(events) > GPU:
        raise ValueError("invalid source trace")
    reads, ram = events.count(FILE), events.count(RAM)
    return dict(file=reads*FRAME_PAIR,h2d=(reads+ram)*CODE,reads=reads,copies=reads+ram,
                hits_gpu=events.count(GPU),hits_ram=ram)


def receipt(bands, events):
    """Seal observed range/copy events in time-major, then decoder-layer order."""
    if not bands or len(bands)%LAYERS or max(bands)>=BANDS:
        raise ValueError("invalid selection witness")
    fmt=Struct("<BBiII"); digest=sha256(); src=bytearray(); total=[0,0]
    for b,(s,off,n,h) in zip(bands,events,strict=True):
        # The live path may execute W4 if the optional file doesn't exist.
        # The complete-study audit separately rejects this as a forecast mismatch.
        wanted={FILE:(b*FRAME_PAIR,FRAME_PAIR,CODE),RAM:(-1,0,CODE),GPU:(-1,0,0),MISSING:(-1,0,0)}
        if s not in wanted or (off,n,h)!=wanted[s]:
            raise ValueError("wrong selected extent or H2D copy")
        digest.update(fmt.pack(b,s,off,n,h));src.append(s);total[0]+=n;total[1]+=h
    return dict(sources=src.hex(),ranges_sha=digest.hexdigest(),file_h2d=total)


class BandResidence:
    """Per-projection true LRU slot ownership; neither owns weights nor sees future IDs."""
    def __init__(self, gpu_slots, host_slots):
        if (type(gpu_slots) is not int or type(host_slots) is not int or
                (gpu_slots,host_slots) not in (CAPS["narrow"],CAPS["wide"])):
            raise ValueError("invalid cached budget")
        self.g, self.h = gpu_slots, host_slots
        self.reset()

    def reset(self):
        self.gpu, self.host = {}, {}

    @staticmethod
    def _slot(tags, capacity, band):
        if band in tags:
            return tags[band]
        if len(tags) == capacity:
            return next(iter(tags.values()))
        return next(s for s in range(capacity) if s not in tags.values())

    @staticmethod
    def _touch(tags, band, slot, cap):
        if band in tags:
            del tags[band]
        elif len(tags) == cap:
            del tags[next(iter(tags))]
        tags[band] = slot

    def resolve(self, band, fetch, stage_host, upload):
        if type(band) is not int or band not in range(BANDS):
            raise ValueError("invalid band ID")
        src = GPU if band in self.gpu else RAM if band in self.host else FILE
        h = self._slot(self.host,self.h,band)
        g = self._slot(self.gpu,self.g,band)
        offset, n, copied = -1, 0, 0
        if src == FILE:
            payload, extents = fetch(band)
            if payload is None and not extents:
                return None,[MISSING,-1,0,0]
            if not isinstance(payload,bytes) or len(payload)!=CODE or extents!=[(band*FRAME_PAIR,FRAME_PAIR)]:
                raise ValueError("unverified residual extent or payload")
            offset,n = extents[0]
        try:
            if src == FILE:
                stage_host(h,payload)
            if src != GPU:
                copied = upload(h,g)
                if copied != CODE:
                    raise ValueError("partial band upload")
        except Exception:
            # A write can fail after overwriting the victim's old slot.
            self.reset()
            raise
        self._touch(self.host,band,h,self.h)
        self._touch(self.gpu,band,g,self.g)
        return g,[src,offset,n,copied]
