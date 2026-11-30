"""Opt-in HQKA enrollment witness. Trust the publisher's separate table pin, never a self-hash."""
from concurrent.futures import wait
from hashlib import sha256
import json
import os
import re
import stat

from .k_anchor import HDR, WIDTH, header_digests
from .k_resident import StageReader
from .k_witness import CHUNK, WitnessReader

MAGIC = b"HQAT0001"
LIMIT = 2 << 20


def _prefix(index, manifest):
    if not isinstance(manifest, str) or not re.fullmatch("[0-9a-f]{64}", manifest):
        raise ValueError("expected pinned manifest SHA-256")
    identity = json.dumps(index, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return MAGIC + bytes.fromhex(manifest) + sha256(identity).digest()


def enroll(root, index, manifest, **reader_opts):
    """Publish only after verifying every complete frame against the authenticated input index."""
    out = bytearray(_prefix(index, manifest))

    class Enrollment(StageReader):
        def verify(self, name, i, size, raw, parent):
            body, digest = super().verify(name, i, size, raw, parent)
            out.extend(HDR.unpack_from(raw)[-2])
            for start in range(0, len(raw), CHUNK):
                out.extend(sha256(raw[start:start+CHUNK]).digest())
            if len(out) > LIMIT:
                raise ValueError("attestation exceeds supported size")
            return body, digest

    reader = Enrollment(root, index, **reader_opts)
    for name in sorted(index):
        depth = len(WIDTH[index[name]["kind"]])
        if len(reader.load(name, depth)[0]) != depth:
            raise ValueError("cannot enroll a missing residual")
    return bytes(out)


def _load(path, pin, index, manifest):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or not 0 < st.st_size <= LIMIT:
            raise ValueError("invalid attestation file")
        data = f.read(LIMIT+1)
    prefix = _prefix(index, manifest)
    if len(data) != st.st_size or sha256(data).hexdigest() != pin or not data.startswith(prefix):
        raise ValueError("different attestation, manifest or frame inventory")
    result = {}; at = len(prefix)
    for name in sorted(index):
        for i, (size, digest) in enumerate(zip(index[name]["size"], index[name]["sha"], strict=True)):
            end = at + 32 + 32*((size+CHUNK-1)//CHUNK)
            if end > len(data):
                raise ValueError("truncated attestation")
            result[name,i] = (bytes.fromhex(digest), data[at:at+32], data[at+32:end])
            at = end
    if at != len(data):
        raise ValueError("trailing attestation bytes")
    return result, at


def attested_reader(path, pin, manifest):
    class Attested(WitnessReader):
        def __init__(self, root, index, **opts):
            self.table, self.table_bytes = _load(path, pin, index, manifest)
            super().__init__(root, index, **opts)
            self.frames = self.first_bytes = self.chunk_count = 0

        def verify(self, name, i, size, raw, parent):
            key = name, i
            if key in self.records:
                return super().verify(name, i, size, raw, parent)
            digest, body_sha, proof = self.table[key]
            m = self.index[name]
            jobs = []
            try:
                for start in range(0, len(raw), CHUNK):
                    jobs.append(self.pool.submit(sha256, raw[start:start+CHUNK]))
                body = bytes(raw[4096:4096+size])
                h = header_digests(name, m["kind"], *m["shape"], i, size, parent, body_sha, self.checksum(body))
                if b"".join(j.result().digest() for j in jobs) != proof:
                    raise ValueError("frame differs from enrolled chunks")
            finally:
                wait(jobs)
            result = self.accept(m, i, size, raw, body, h, digest)
            if name in self.eligible:
                self.records[key] = self._binding(name, i, size, raw, parent), digest, proof
                self.digest_bytes += len(proof)
            self.frames += 1; self.first_bytes += len(raw); self.chunk_count += len(jobs)
            return result

        def auth_receipt(self):
            return dict(mode="attested", frames=self.frames, bytes=self.first_bytes, **self.stats())

        def attest_receipt(self):
            return dict(table=pin, manifest=manifest, bytes=self.table_bytes, chunks=self.chunk_count)

    return Attested
