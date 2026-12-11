"""Opt-in versioned 4096-byte-aligned progressive pack container (HQSP0001) for symmetric 2+2+2+2 + RHT-128.

Preserves all HARP-Q container invariants (D-005, D-006, D-007) without altering v1/v2 formats:
  - Every packet starts on a 4096-byte offset and is zero-padded to a 4096-byte multiple (O_DIRECT ready).
  - Stage 0 (base.pack) is self-sufficient to execute standalone.
  - Optional residual stages (refine-1.pack, refine-2.pack, refine-3.pack) each cryptographically
    bind their parent stage's SHA-256, mode, geometry, and RHT-128 seed.
  - Two integrity layers: exact Castagnoli CRC32C (header + payload) and SHA-256 (payload + index).
  - Missing optional residual pack files or corrupted optional packets (in resilient mode) cleanly
    fall back to the longest verified contiguous prefix without crashing.
"""
from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass
import hashlib
import json
import mmap
import os
from pathlib import Path
import struct
from typing import Mapping

import numpy as np

from .integrity import ChecksumMismatchError, IntegrityError, crc32c, sha256_bytes
from .symmetric_progressive import SymmetricProgressiveMatrix, SymmetricStage

PACK_MAGIC = b"HQSP0001"
PACK_MAGIC_V2 = b"HQSP0002"
INDEX_MAGIC = b"HQSI0001"
INDEX_MAGIC_V2 = b"HQSI0002"
FORMAT_VERSION = 1
FORMAT_VERSION_V2 = 2
VALID_GROUP_SIZES = (32, 64, 128)
ALIGNMENT = 4096
HEADER_STRUCT = struct.Struct("<8sHHBBHIIIIQQQII")
# Check exact header size: 8+2+2+1+1+2+16+8+8+8+4+4 = 64 bytes
assert HEADER_STRUCT.size == 64

STAGE_FILES = ("base.pack", "refine-1.pack", "refine-2.pack", "refine-3.pack")
MODE_TO_ID = {"nested": 0, "clipped_nested": 1, "adaptive": 2}
ID_TO_MODE = {v: k for k, v in MODE_TO_ID.items()}


def _align_up(size: int, alignment: int = ALIGNMENT) -> int:
    rem = size % alignment
    return size if rem == 0 else size + (alignment - rem)


_NATIVE_CRC32C_FN = None


def register_native_crc32c_lib(lib_path: str | Path) -> bool:
    """Register a native shared library exporting harpq_crc32c(data, len, crc) -> uint32.

    Validates exact Castagnoli test vector CRC32C(b"123456789") == 0xe3069283 before activating.
    """
    global _NATIVE_CRC32C_FN
    lib = ct.CDLL(str(lib_path))
    fn = getattr(lib, "harpq_crc32c", None)
    if fn is None:
        return False
    fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_uint32]
    fn.restype = ct.c_uint32
    test_buf = (ct.c_ubyte * 9).from_buffer_copy(b"123456789")
    if int(fn(ct.addressof(test_buf), 9, 0)) != 0xE3069283:
        raise IntegrityError(f"native harpq_crc32c in {lib_path} failed Castagnoli self-test")
    _NATIVE_CRC32C_FN = fn
    return True


def _maybe_autoload_native_crc32c() -> None:
    env_lib = os.environ.get("HARPQ_CRC32C_LIB")
    if env_lib and Path(env_lib).is_file():
        register_native_crc32c_lib(env_lib)


def _fast_crc32c(data: bytes | bytearray | memoryview) -> int:
    """Exact Castagnoli CRC-32C; uses native SSE4.2 when registered, else pure-Python slice-by-4."""
    if _NATIVE_CRC32C_FN is None and os.environ.get("HARPQ_CRC32C_LIB"):
        _maybe_autoload_native_crc32c()
    n = len(data)
    if _NATIVE_CRC32C_FN is not None and n > 0:
        mv = memoryview(data).cast("B")
        if mv.c_contiguous:
            arr = (ct.c_ubyte * n).from_buffer(mv) if not mv.readonly else None
            if arr is not None:
                return int(_NATIVE_CRC32C_FN(ct.addressof(arr), n, 0))
            if isinstance(data, bytes):
                return int(_NATIVE_CRC32C_FN(ct.cast(ct.c_char_p(data), ct.c_void_p), n, 0))
            # Read-only memoryview slice (e.g. from bytes/mmap): pass raw buffer pointer via numpy zero-copy view
            buf_arr = np.frombuffer(mv, dtype=np.uint8)
            return int(_NATIVE_CRC32C_FN(int(buf_arr.ctypes.data), n, 0))
    # For small buffers (< 4 KiB) call canonical reference directly.
    if n < 4096:
        return crc32c(data)
    return _crc32c_fast_impl(data)


def _build_crc32c_tables() -> tuple[tuple[int, ...], ...]:
    poly = 0x82F63B78
    t0 = [0] * 256
    for i in range(256):
        v = i
        for _ in range(8):
            v = (v >> 1) ^ (poly if (v & 1) else 0)
        t0[i] = v & 0xFFFFFFFF
    tables = [t0]
    for _ in range(3):
        prev = tables[-1]
        cur = [0] * 256
        for i in range(256):
            cur[i] = ((prev[i] >> 8) ^ t0[prev[i] & 0xFF]) & 0xFFFFFFFF
        tables.append(cur)
    return tuple(tuple(t) for t in tables)


_T0, _T1, _T2, _T3 = _build_crc32c_tables()


def _crc32c_fast_impl(data: bytes | bytearray | memoryview) -> int:
    mv = memoryview(data).cast("B")
    n = len(mv)
    crc = 0xFFFFFFFF
    t0, t1, t2, t3 = _T0, _T1, _T2, _T3
    n4 = n - (n & 3)
    if n4:
        for word in memoryview(data)[:n4].cast("I"):
            c = crc ^ word
            crc = t3[c & 0xFF] ^ t2[(c >> 8) & 0xFF] ^ t1[(c >> 16) & 0xFF] ^ t0[(c >> 24) & 0xFF]
    for idx in range(n4, n):
        crc = t0[(crc ^ mv[idx]) & 0xFF] ^ (crc >> 8)
    return (crc ^ 0xFFFFFFFF) & 0xFFFFFFFF


@dataclass(frozen=True)
class StagePacketRecord:
    matrix_name: str
    stage_index: int
    file_name: str
    offset: int
    payload_bytes: int
    aligned_bytes: int
    code_bytes: int
    scale_bytes: int
    crc32c: int
    sha256: str
    parent_sha256: str
    orig_rows: int
    orig_cols: int
    pad_rows: int
    pad_cols: int
    mode: str
    rotated: bool
    seed: int
    group_size: int = 128


@dataclass(frozen=True)
class StageLoadResult:
    matrix_name: str
    stage_index: int
    stage: SymmetricStage
    disk_bytes_read: int
    payload_bytes_read: int
    used_odirect: bool
    sha256: str


@dataclass(frozen=True)
class LoadReport:
    matrix_name: str
    requested_prefix: int
    achieved_prefix: int
    disk_bytes_read: int
    payload_bytes_read: int
    read_calls: int
    used_odirect: bool
    rejected_stages: tuple[tuple[int, str], ...]


def encode_packet_header(
    *,
    stage_index: int,
    mode: str,
    rotated: bool,
    orig_shape: tuple[int, int],
    padded_shape: tuple[int, int],
    seed: int,
    code_bytes: int,
    scale_bytes: int,
    payload_crc: int,
    group_size: int = 128,
) -> bytes:
    if group_size not in VALID_GROUP_SIZES:
        raise ValueError(f"unsupported group_size={group_size}; expected one of {VALID_GROUP_SIZES}")
    mode_id = MODE_TO_ID[mode]
    use_v2 = group_size != 128
    magic = PACK_MAGIC_V2 if use_v2 else PACK_MAGIC
    version = FORMAT_VERSION_V2 if use_v2 else FORMAT_VERSION
    header_group_field = group_size if use_v2 else 0
    body_without_hcrc = struct.pack(
        "<8sHHBBHIIIIQQQI",
        magic,
        version,
        stage_index,
        mode_id,
        1 if rotated else 0,
        header_group_field,
        orig_shape[0],
        orig_shape[1],
        padded_shape[0],
        padded_shape[1],
        int(seed) & ((1 << 64) - 1),
        code_bytes,
        scale_bytes,
        payload_crc & 0xFFFFFFFF,
    )
    hcrc = crc32c(body_without_hcrc)
    return body_without_hcrc + struct.pack("<I", hcrc)


def decode_packet_header(raw: bytes | memoryview) -> dict:
    if len(raw) != HEADER_STRUCT.size:
        raise IntegrityError(f"packet header must be {HEADER_STRUCT.size} bytes")
    (
        magic,
        version,
        stage_index,
        mode_id,
        rotated_flag,
        group_field,
        orig_r,
        orig_c,
        pad_r,
        pad_c,
        seed,
        code_bytes,
        scale_bytes,
        payload_crc,
        header_crc,
    ) = HEADER_STRUCT.unpack(raw)
    if magic == PACK_MAGIC:
        if version != FORMAT_VERSION or group_field != 0:
            raise IntegrityError(f"unsupported packet version={version} reserved={group_field}")
        group_size = 128
    elif magic == PACK_MAGIC_V2:
        if version != FORMAT_VERSION_V2 or group_field not in VALID_GROUP_SIZES:
            raise IntegrityError(f"unsupported HQSP0002 version={version} group_size={group_field}")
        group_size = int(group_field)
    else:
        raise IntegrityError(f"invalid packet magic: {magic!r}")
    expected_hcrc = crc32c(raw[:60])
    if header_crc != expected_hcrc:
        raise ChecksumMismatchError(
            f"packet header CRC32C mismatch: expected {expected_hcrc:08x}, got {header_crc:08x}"
        )
    if mode_id not in ID_TO_MODE:
        raise IntegrityError(f"unknown symmetric mode id: {mode_id}")
    if rotated_flag not in (0, 1):
        raise IntegrityError(f"invalid rotated flag: {rotated_flag}")
    return {
        "stage_index": stage_index,
        "mode": ID_TO_MODE[mode_id],
        "rotated": bool(rotated_flag),
        "group_size": group_size,
        "original_shape": (orig_r, orig_c),
        "padded_shape": (pad_r, pad_c),
        "seed": seed,
        "code_bytes": code_bytes,
        "scale_bytes": scale_bytes,
        "payload_crc32c": payload_crc,
    }


class SymmetricPackWriter:
    """Streaming writer for HQSP0001 4096-byte-aligned progressive packs (constant host RAM)."""

    def __init__(
        self,
        out_dir: str | Path,
        *,
        max_stages: int = 4,
        metadata: Mapping[str, object] | None = None,
    ) -> None:
        if not 1 <= max_stages <= 4:
            raise ValueError(f"unsupported max stage count: {max_stages}")
        self.out_path = Path(out_dir)
        self.out_path.mkdir(parents=True, exist_ok=True)
        self.max_stages = max_stages
        self.metadata = dict(metadata) if metadata is not None else {}
        self._stage_streams = [open(self.out_path / STAGE_FILES[s], "wb") for s in range(max_stages)]
        self._stage_offsets = [0] * max_stages
        self._records: list[dict] = []
        self._matrix_summaries: dict[str, dict] = {}
        self._uses_v2 = False
        self._finalized = False

    def __enter__(self) -> "SymmetricPackWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None and not self._finalized:
            self.finalize()
        else:
            self._close_streams()

    def _close_streams(self) -> None:
        for f in self._stage_streams:
            if not f.closed:
                f.close()

    def add_matrix(self, name: str, mat: SymmetricProgressiveMatrix) -> None:
        if self._finalized:
            raise RuntimeError("SymmetricPackWriter already finalized")
        if name in self._matrix_summaries:
            raise ValueError(f"duplicate matrix name in pack: {name}")
        if mat.stage_count > self.max_stages:
            raise ValueError(f"matrix {name} has {mat.stage_count} stages > max_stages={self.max_stages}")
        parent_sha = ""
        mat_stage_bytes: list[int] = []
        for s_idx, stage in enumerate(mat.stages):
            scale_raw = (
                b""
                if stage.scales is None
                else np.ascontiguousarray(stage.scales, dtype="<f2").tobytes()
            )
            payload = stage.packed_codes + scale_raw
            p_crc = _fast_crc32c(payload)
            p_sha = sha256_bytes(payload)
            header = encode_packet_header(
                stage_index=s_idx,
                mode=mat.mode,
                rotated=mat.rotated,
                orig_shape=mat.original_shape,
                padded_shape=mat.padded_shape,
                seed=mat.seed,
                code_bytes=len(stage.packed_codes),
                scale_bytes=len(scale_raw),
                payload_crc=p_crc,
                group_size=mat.group_size,
            )
            if mat.group_size != 128:
                self._uses_v2 = True
            frame_len = HEADER_STRUCT.size + len(payload)
            aligned_len = _align_up(frame_len, ALIGNMENT)
            pad_len = aligned_len - frame_len

            offset = self._stage_offsets[s_idx]
            assert offset % ALIGNMENT == 0
            f = self._stage_streams[s_idx]
            f.write(header)
            f.write(payload)
            if pad_len:
                f.write(b"\x00" * pad_len)
            self._stage_offsets[s_idx] += aligned_len
            mat_stage_bytes.append(aligned_len)

            rec_dict = {
                    "matrix_name": name,
                    "stage_index": s_idx,
                    "file_name": STAGE_FILES[s_idx],
                    "offset": offset,
                    "payload_bytes": len(payload),
                    "aligned_bytes": aligned_len,
                    "code_bytes": len(stage.packed_codes),
                    "scale_bytes": len(scale_raw),
                    "crc32c": p_crc,
                    "sha256": p_sha,
                    "parent_sha256": parent_sha,
                    "orig_rows": mat.original_shape[0],
                    "orig_cols": mat.original_shape[1],
                    "pad_rows": mat.padded_shape[0],
                    "pad_cols": mat.padded_shape[1],
                    "mode": mat.mode,
                    "rotated": mat.rotated,
                    "seed": mat.seed,
                }
            if mat.group_size != 128:
                rec_dict["group_size"] = mat.group_size
            self._records.append(rec_dict)
            parent_sha = p_sha

        summary = {
            "original_shape": list(mat.original_shape),
            "padded_shape": list(mat.padded_shape),
            "mode": mat.mode,
            "rotated": mat.rotated,
            "seed": mat.seed,
            "stage_count": mat.stage_count,
            "aligned_stage_bytes": mat_stage_bytes,
        }
        if mat.group_size != 128:
            summary["group_size"] = mat.group_size
        self._matrix_summaries[name] = summary

    def finalize(self) -> dict:
        if self._finalized:
            raise RuntimeError("SymmetricPackWriter already finalized")
        if not self._matrix_summaries:
            self._close_streams()
            raise ValueError("no matrices written to SymmetricPackWriter")
        self._close_streams()
        idx_magic = INDEX_MAGIC_V2 if self._uses_v2 else INDEX_MAGIC
        pkt_magic = PACK_MAGIC_V2 if self._uses_v2 else PACK_MAGIC
        fmt_ver = FORMAT_VERSION_V2 if self._uses_v2 else FORMAT_VERSION
        index_parts = [struct.pack("<8sII", idx_magic, fmt_ver, len(self._records))]
        for rec in self._records:
            encoded = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
            index_parts.append(struct.pack("<I", len(encoded)))
            index_parts.append(encoded)
        index_blob = b"".join(index_parts)
        (self.out_path / "index.bin").write_bytes(index_blob)
        index_sha = sha256_bytes(index_blob)

        stage_file_sizes = {STAGE_FILES[s]: self._stage_offsets[s] for s in range(self.max_stages)}
        manifest = {
            "format": pkt_magic.decode("ascii"),
            "version": fmt_ver,
            "alignment": ALIGNMENT,
            "index_sha256": index_sha,
            "matrix_count": len(self._matrix_summaries),
            "stage_files": list(STAGE_FILES[: self.max_stages]),
            "stage_file_bytes": stage_file_sizes,
            "matrices": self._matrix_summaries,
            "metadata": self.metadata,
        }
        (self.out_path / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False)
        )
        self._finalized = True
        return manifest


def write_symmetric_pack(
    out_dir: str | Path,
    matrices: Mapping[str, SymmetricProgressiveMatrix],
    *,
    metadata: Mapping[str, object] | None = None,
) -> dict:
    """Serialize symmetric progressive matrices into a 4096-byte-aligned HQSP0001 pack directory."""
    if not matrices:
        raise ValueError("matrices mapping must be non-empty")
    max_stages = max(m.stage_count for m in matrices.values())
    with SymmetricPackWriter(out_dir, max_stages=max_stages, metadata=metadata) as writer:
        for name in sorted(matrices.keys()):
            writer.add_matrix(name, matrices[name])
        return writer.finalize()


def _read_aligned_extent(
    file_path: Path,
    offset: int,
    aligned_bytes: int,
    *,
    use_odirect: bool,
) -> tuple[bytes, bool]:
    if offset % ALIGNMENT != 0 or aligned_bytes % ALIGNMENT != 0:
        raise IntegrityError("extent offset and length must be 4096-byte aligned")
    if not hasattr(os, "pread"):
        with file_path.open("rb") as f:
            f.seek(offset)
            raw = f.read(aligned_bytes)
        if len(raw) != aligned_bytes:
            raise IntegrityError(
                f"short read on {file_path.name}: expected {aligned_bytes}, got {len(raw)}"
            )
        return raw, False
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
    odirect_flag = getattr(os, "O_DIRECT", 0)
    did_odirect = False
    if use_odirect and odirect_flag:
        flags |= odirect_flag
        did_odirect = True
    fd = os.open(file_path, flags)
    try:
        if did_odirect:
            # mmap anonymous page-aligned buffer guarantees 4096B pointer alignment for O_DIRECT
            buf = mmap.mmap(-1, aligned_bytes)
            try:
                with memoryview(buf) as view:
                    got = os.preadv(fd, [view], offset)
                    if got != aligned_bytes:
                        raise IntegrityError(
                            f"short O_DIRECT read on {file_path.name}: expected {aligned_bytes}, got {got}"
                        )
                    out = bytes(view)
                return out, True
            finally:
                buf.close()
        raw = os.pread(fd, aligned_bytes, offset)
        if len(raw) != aligned_bytes:
            raise IntegrityError(
                f"short pread on {file_path.name}: expected {aligned_bytes}, got {len(raw)}"
            )
        return raw, False
    finally:
        os.close(fd)


class SymmetricPackReader:
    """Verified reader for HQSP0001 aligned progressive packs with base-sufficient fallback."""

    def __init__(self, pack_dir: str | Path, *, use_odirect: bool = False) -> None:
        self.pack_dir = Path(pack_dir)
        self.use_odirect = use_odirect
        self.manifest = json.loads((self.pack_dir / "manifest.json").read_text())
        fmt = self.manifest.get("format")
        ver = self.manifest.get("version")
        if (fmt, ver) not in (
            (PACK_MAGIC.decode("ascii"), FORMAT_VERSION),
            (PACK_MAGIC_V2.decode("ascii"), FORMAT_VERSION_V2),
        ):
            raise IntegrityError(f"unsupported manifest format={fmt!r} version={ver!r}")
        if self.manifest.get("alignment") != ALIGNMENT:
            raise IntegrityError("unexpected pack alignment")

        index_blob = (self.pack_dir / "index.bin").read_bytes()
        if sha256_bytes(index_blob) != self.manifest["index_sha256"]:
            raise ChecksumMismatchError("index.bin SHA-256 mismatch against manifest.json")

        magic, version, count = struct.unpack_from("<8sII", index_blob, 0)
        if (magic, version) not in (
            (INDEX_MAGIC, FORMAT_VERSION),
            (INDEX_MAGIC_V2, FORMAT_VERSION_V2),
        ):
            raise IntegrityError("corrupt index.bin header")
        pos = 16
        self.records: dict[tuple[str, int], StagePacketRecord] = {}
        self.matrix_names: list[str] = []
        seen_names: set[str] = set()
        for _ in range(count):
            (rec_len,) = struct.unpack_from("<I", index_blob, pos)
            pos += 4
            rec_dict = json.loads(index_blob[pos : pos + rec_len].decode("utf-8"))
            pos += rec_len
            rec = StagePacketRecord(**rec_dict)
            if rec.offset % ALIGNMENT != 0 or rec.aligned_bytes % ALIGNMENT != 0:
                raise IntegrityError(f"unaligned record for {rec.matrix_name} stage {rec.stage_index}")
            self.records[(rec.matrix_name, rec.stage_index)] = rec
            if rec.matrix_name not in seen_names:
                seen_names.add(rec.matrix_name)
                self.matrix_names.append(rec.matrix_name)
        if pos != len(index_blob):
            raise IntegrityError("trailing bytes in index.bin")

    def load_stage(
        self,
        matrix_name: str,
        stage_index: int,
        *,
        expected_parent_sha256: str | None = None,
    ) -> StageLoadResult:
        """Read and verify a single progressive stage extent (zero re-read of earlier stages)."""
        if not 0 <= stage_index <= 3:
            raise ValueError("stage_index must be in [0, 3]")
        if (matrix_name, 0) not in self.records:
            raise KeyError(f"matrix not found in pack index: {matrix_name}")
        rec = self.records.get((matrix_name, stage_index))
        if rec is None:
            raise KeyError(f"stage {stage_index} not found for matrix: {matrix_name}")
        base_rec = self.records[(matrix_name, 0)]
        file_path = self.pack_dir / rec.file_name
        if not file_path.exists():
            raise FileNotFoundError(f"stage pack file missing: {file_path}")
        if stage_index > 0 and expected_parent_sha256 is not None:
            if rec.parent_sha256 != expected_parent_sha256:
                raise IntegrityError(
                    f"parent SHA-256 mismatch at stage {stage_index}: "
                    f"expected {expected_parent_sha256}, got {rec.parent_sha256}"
                )
        raw, did_od = _read_aligned_extent(
            file_path, rec.offset, rec.aligned_bytes, use_odirect=self.use_odirect
        )
        hdr = decode_packet_header(memoryview(raw)[: HEADER_STRUCT.size])
        if (
            hdr["stage_index"] != stage_index
            or hdr["mode"] != base_rec.mode
            or hdr["rotated"] != base_rec.rotated
            or hdr["group_size"] != base_rec.group_size
            or hdr["seed"] != base_rec.seed
            or hdr["original_shape"] != (base_rec.orig_rows, base_rec.orig_cols)
            or hdr["padded_shape"] != (base_rec.pad_rows, base_rec.pad_cols)
            or hdr["code_bytes"] != rec.code_bytes
            or hdr["scale_bytes"] != rec.scale_bytes
        ):
            raise IntegrityError(f"packet header metadata mismatch at stage {stage_index}")

        payload = memoryview(raw)[
            HEADER_STRUCT.size : HEADER_STRUCT.size + rec.payload_bytes
        ]
        actual_crc = _fast_crc32c(payload)
        if actual_crc != hdr["payload_crc32c"] or actual_crc != rec.crc32c:
            raise ChecksumMismatchError(
                f"CRC32C mismatch at {matrix_name} stage {stage_index}: "
                f"got {actual_crc:08x}, expected {rec.crc32c:08x}"
            )
        actual_sha = sha256_bytes(payload)
        if actual_sha != rec.sha256:
            raise ChecksumMismatchError(f"SHA-256 mismatch at {matrix_name} stage {stage_index}")

        packed_codes = bytes(payload[: rec.code_bytes])
        if rec.scale_bytes == 0:
            scales = None
        else:
            scale_shape = (
                base_rec.pad_rows // 128,
                base_rec.pad_cols // 128,
                128,
                128 // base_rec.group_size,
            )
            scales = np.frombuffer(
                bytes(payload[rec.code_bytes : rec.code_bytes + rec.scale_bytes]),
                dtype="<f2",
            ).reshape(scale_shape).copy()

        return StageLoadResult(
            matrix_name=matrix_name,
            stage_index=stage_index,
            stage=SymmetricStage(packed_codes=packed_codes, scales=scales),
            disk_bytes_read=rec.aligned_bytes,
            payload_bytes_read=rec.payload_bytes,
            used_odirect=did_od,
            sha256=actual_sha,
        )

    def load_matrix(
        self,
        matrix_name: str,
        requested_prefix: int = 4,
        *,
        strict: bool = False,
    ) -> tuple[SymmetricProgressiveMatrix, LoadReport]:
        """Load stages 0..requested_prefix-1 with integrity checks and base-sufficient fallback."""
        if not 1 <= requested_prefix <= 4:
            raise ValueError("requested_prefix must be in [1, 4]")
        if (matrix_name, 0) not in self.records:
            raise KeyError(f"matrix not found in pack index: {matrix_name}")

        stages: list[SymmetricStage] = []
        rejected: list[tuple[int, str]] = []
        disk_bytes = 0
        payload_bytes = 0
        reads = 0
        used_odirect = False
        prev_sha = ""
        base_rec = self.records[(matrix_name, 0)]

        for s_idx in range(requested_prefix):
            rec = self.records.get((matrix_name, s_idx))
            if rec is None:
                if s_idx == 0:
                    raise IntegrityError(f"mandatory base stage missing for {matrix_name}")
                break
            file_path = self.pack_dir / rec.file_name
            if not file_path.exists():
                if s_idx == 0:
                    raise FileNotFoundError(f"mandatory base pack missing: {file_path}")
                rejected.append((s_idx, f"missing optional pack file {rec.file_name}"))
                break
            try:
                if s_idx > 0 and rec.parent_sha256 != prev_sha:
                    raise IntegrityError(
                        f"parent SHA-256 mismatch at stage {s_idx}: expected {prev_sha}, got {rec.parent_sha256}"
                    )
                raw, did_od = _read_aligned_extent(
                    file_path, rec.offset, rec.aligned_bytes, use_odirect=self.use_odirect
                )
                used_odirect = used_odirect or did_od
                disk_bytes += rec.aligned_bytes
                reads += 1

                hdr = decode_packet_header(memoryview(raw)[: HEADER_STRUCT.size])
                if (
                    hdr["stage_index"] != s_idx
                    or hdr["mode"] != base_rec.mode
                    or hdr["rotated"] != base_rec.rotated
                    or hdr["seed"] != base_rec.seed
                    or hdr["original_shape"] != (base_rec.orig_rows, base_rec.orig_cols)
                    or hdr["padded_shape"] != (base_rec.pad_rows, base_rec.pad_cols)
                    or hdr["code_bytes"] != rec.code_bytes
                    or hdr["scale_bytes"] != rec.scale_bytes
                ):
                    raise IntegrityError(f"packet header metadata mismatch at stage {s_idx}")

                payload = memoryview(raw)[
                    HEADER_STRUCT.size : HEADER_STRUCT.size + rec.payload_bytes
                ]
                actual_crc = _fast_crc32c(payload)
                if actual_crc != hdr["payload_crc32c"] or actual_crc != rec.crc32c:
                    raise ChecksumMismatchError(
                        f"CRC32C mismatch at {matrix_name} stage {s_idx}: got {actual_crc:08x}, expected {rec.crc32c:08x}"
                    )
                actual_sha = sha256_bytes(payload)
                if actual_sha != rec.sha256:
                    raise ChecksumMismatchError(
                        f"SHA-256 mismatch at {matrix_name} stage {s_idx}"
                    )

                packed_codes = bytes(payload[: rec.code_bytes])
                if rec.scale_bytes == 0:
                    scales = None
                else:
                    scale_shape = (
                        base_rec.pad_rows // 128,
                        base_rec.pad_cols // 128,
                        128,
                        128 // base_rec.group_size,
                    )
                    scales = np.frombuffer(
                        bytes(payload[rec.code_bytes : rec.code_bytes + rec.scale_bytes]),
                        dtype="<f2",
                    ).reshape(scale_shape).copy()

                stages.append(SymmetricStage(packed_codes=packed_codes, scales=scales))
                payload_bytes += rec.payload_bytes
                prev_sha = actual_sha
            except (IntegrityError, ChecksumMismatchError) as exc:
                if s_idx == 0 or strict:
                    raise
                rejected.append((s_idx, str(exc)))
                break

        mat = SymmetricProgressiveMatrix(
            original_shape=(base_rec.orig_rows, base_rec.orig_cols),
            padded_shape=(base_rec.pad_rows, base_rec.pad_cols),
            tile_shape=(128, 128),
            group_size=base_rec.group_size,
            mode=base_rec.mode,
            rotated=base_rec.rotated,
            seed=base_rec.seed,
            stages=tuple(stages),
        )
        report = LoadReport(
            matrix_name=matrix_name,
            requested_prefix=requested_prefix,
            achieved_prefix=len(stages),
            disk_bytes_read=disk_bytes,
            payload_bytes_read=payload_bytes,
            read_calls=reads,
            used_odirect=used_odirect,
            rejected_stages=tuple(rejected),
        )
        return mat, report
