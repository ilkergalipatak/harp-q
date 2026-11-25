"""Opt-in v2 chunk files. Existing v1 writers/readers are intentionally unchanged."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import struct
from types import MappingProxyType
from typing import Mapping

from .chunk_codec import ChunkCodecError, ChunkLayout, checked_int, extract_chunk, plan_chunks
from .chunk_runtime import ChunkReadError
from .container import ContainerFormatError, PacketRecord, pack_name_for_stage
from .integrity import crc32c, sha256_file
from .quantization import ProgressiveQuantizedMatrix

_HEADER = struct.Struct('<8sHHI')
_DEMAND = struct.Struct('<8s32sI')  # magic/version, exact manifest SHA-256, index record count
_MANIFEST_LIMIT = 16 * 1024 * 1024
_INDEX_LIMIT = 64 * 1024 * 1024
_RECORD_LIMIT = 100000


class ChunkContainerError(ContainerFormatError):
    """Fatal metadata, version, resource or immutable-file contract violation."""


def _int(value, label, minimum=0, maximum=2**63 - 1):
    try:
        return checked_int(value, label, minimum, maximum)
    except ChunkCodecError as error:
        raise ChunkContainerError(str(error)) from error


def _wire(value):
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode('utf-8')
    except (ValueError, TypeError, UnicodeError, RecursionError) as error:
        raise ChunkContainerError('invalid finite JSON metadata') from error


def _json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ChunkContainerError('duplicate JSON key')
            result[key] = value
        return result
    def walk(value, depth=0):
        if depth > 64:
            raise ChunkContainerError('JSON nesting limit')
        if isinstance(value, dict):
            for key, child in value.items():
                key.encode('utf-8')
                walk(child, depth + 1)
        elif isinstance(value, list):
            for child in value:
                walk(child, depth + 1)
        elif isinstance(value, float) and not math.isfinite(value):
            raise ChunkContainerError('nonfinite JSON value')
        elif isinstance(value, int) and not -(2**63) <= value <= 2**64 - 1:
            raise ChunkContainerError('JSON integer range')
        elif isinstance(value, str):
            value.encode('utf-8')
    try:
        result = json.loads(data.decode('utf-8'), object_pairs_hook=pairs)
        if not isinstance(result, dict):
            raise ChunkContainerError('JSON root must be an object')
        walk(result)
        return result
    except (ValueError, UnicodeError, RecursionError) as error:
        raise ChunkContainerError('invalid bounded JSON') from error


def _id(value):
    if not isinstance(value, str) or not value or '\0' in value:
        raise ChunkContainerError('invalid identifier')
    return value


def _packet_id(name, stage, chunk):
    return f'{name}:chunk:{chunk}:stage:{stage}'


def _metadata(name, layout, chunk, stage, user):
    return dict(codec='harpq-progressive-chunk', codec_version=1, matrix_id=name,
                stage_index=stage, chunk_index=chunk.index, tile_row=chunk.tile_row,
                tile_column=chunk.tile_column, tile_count=chunk.tile_count,
                scale_dtype='float16-le', scale_shape=list(chunk.scale_shape),
                code_bytes=chunk.code_bytes, user=user)


def write_chunked_container(
    path: str | os.PathLike[str], matrices: Mapping[str, ProgressiveQuantizedMatrix], *,
    max_packet_bytes: int = 256 * 1024, metadata: dict | None = None,
    matrix_metadata: dict | None = None, checksum=crc32c,
) -> dict:
    """Write only a NEW directory; publish manifest last, never overwrite or delete.

    A failed write can leave an incomplete directory for inspection. Offline input
    matrices are already resident; payloads are extracted one at a time, not refit.
    """
    if not isinstance(matrices, Mapping) or not matrices:
        raise ChunkContainerError('matrices must be a nonempty mapping')
    for name, matrix in matrices.items():
        _id(name)
        if not isinstance(matrix, ProgressiveQuantizedMatrix):
            raise ChunkContainerError('matrix must be a ProgressiveQuantizedMatrix')
    user = _json(_wire({} if metadata is None else metadata))
    per_matrix = _json(_wire({} if matrix_metadata is None else matrix_metadata))
    if set(per_matrix) - set(matrices):
        raise ChunkContainerError('metadata names an unknown matrix')
    layouts, catalog = {}, []
    for name in sorted(matrices):
        _id(name)
        matrix = matrices[name]
        if matrix.tile_shape != (128, 128):
            raise ChunkContainerError('v2 requires 128x128 tiles')
        layout = plan_chunks(matrix.original_shape, group_size=matrix.group_size,
                             stage_count=matrix.stage_count, max_packet_bytes=max_packet_bytes)
        layouts[name] = layout
        catalog.append(dict(id=name, original_shape=list(layout.original_shape),
            padded_shape=list(layout.padded_shape), tile_shape=[128, 128],
            group_size=layout.group_size, total_stage_count=layout.stage_count,
            chunk_tile_columns=layout.chunk_tile_columns,
            user=_json(_wire(per_matrix.get(name, {})))))
    count = sum(l.chunk_count * l.stage_count for l in layouts.values())
    _int(count, 'record count', 1, _RECORD_LIMIT)
    destination = Path(path)
    destination.mkdir(mode=0o700)  # Exclusive reservation, including dangling symlink rejection.
    with (destination / 'boot.pack').open('xb'):
        pass
    records, packs = [], [dict(name='boot.pack', size=0, sha256=hashlib.sha256(b'').hexdigest())]
    for stage in range(max(l.stage_count for l in layouts.values())):
        pack = pack_name_for_stage(stage)
        with (destination / pack).open('xb') as stream:
            for entry in catalog:
                name, layout = entry['id'], layouts[entry['id']]
                if stage >= layout.stage_count:
                    continue
                for chunk in layout.chunks():
                    payload = extract_chunk(matrices[name], layout, chunk.index, stage)
                    record = PacketRecord(_packet_id(name, stage, chunk.index), stage, pack,
                        stream.tell(), len(payload), checksum(payload),
                        () if stage == 0 else (_packet_id(name, stage - 1, chunk.index),),
                        stage > 0, _metadata(name, layout, chunk, stage, entry['user']))
                    records.append(record.to_dict())
                    stream.write(payload)
                    stream.write(b'\0' * (chunk.physical_bytes - len(payload)))
        packs.append(dict(name=pack, size=(destination / pack).stat().st_size,
                          sha256=sha256_file(destination / pack, chunk_size=65536)))
    return _finish_container(destination, records, packs, catalog, user)


def _finish_container(destination, records, packs, catalog, user):
    index = bytearray(_HEADER.pack(b'HARPQIDX', 2, 0, len(records)))
    for record in records:
        encoded = _wire(record)
        if len(encoded) > _MANIFEST_LIMIT or len(index) + len(encoded) + 4 > _INDEX_LIMIT:
            raise ChunkContainerError('index metadata size limit')
        index += struct.pack('<I', len(encoded)) + encoded
    with (destination / 'index.bin').open('xb') as stream:
        stream.write(index)
    manifest = dict(format='harpq-container', format_version=2, alignment=4096,
        index=dict(name='index.bin', size=len(index), sha256=hashlib.sha256(index).hexdigest()),
        packet_count=len(records), packs=packs, matrices=catalog, metadata=user)
    encoded = _wire(manifest)
    if len(encoded) > _MANIFEST_LIMIT:
        raise ChunkContainerError('manifest size limit')
    with (destination / 'manifest.json').open('xb') as stream:
        stream.write(encoded)
    return manifest


def write_matrix_subset(destination, source, matrix_ids):
    """Offline copy from a verified v2 reader. No dequantization; manifest is published last."""
    ids=tuple(matrix_ids)
    if not ids or len(set(ids))!=len(ids) or set(ids)-source.layouts.keys():
        raise ChunkContainerError('expected unique existing matrices')
    manifest=source.manifest
    selected=set(ids)
    catalog=[e for e in manifest['matrices'] if e['id'] in selected]
    by_pack={}
    for r in source.records:
        if r.metadata['matrix_id'] in selected:
            by_pack.setdefault(r.pack_name,[]).append(r)
    if sum(map(len,by_pack.values()))!=sum(source.layout(n).chunk_count*source.layout(n).stage_count for n in ids):
        raise ChunkContainerError('offline subset requires all requested stages')
    out=Path(destination)
    out.mkdir(mode=0o700)
    packs=[];records=[]
    for info in manifest['packs']:
        name=info['name']
        if name!='boot.pack' and name not in by_pack: continue
        digest=hashlib.sha256()
        with (out/name).open('xb') as f:
            for r in by_pack.get(name,()):
                data=source.read_chunk(r.metadata['matrix_id'],r.stage,r.metadata['chunk_index'])
                item=r.to_dict();item['offset']=f.tell();records.append(item)
                pad=bytes(-len(data)%4096)
                f.write(data);f.write(pad);digest.update(data);digest.update(pad)
            packs.append(dict(name=name,size=f.tell(),sha256=digest.hexdigest()))
    return _finish_container(out,records,packs,catalog,manifest['metadata'])


class ChunkedContainerReader:
    """Owner-thread-confined POSIX v2 reader. Use as a context manager; files immutable."""

    def __init__(self, path: str | os.PathLike[str], *,
                 max_packet_bytes: int = 256 * 1024 * 1024, checksum=crc32c,
                 trusted_demand_sha256: str | None = None):
        self._checksum = checksum
        self._physical_hashes = None
        self._files = {}
        self._closed = False
        self._packet_limit = _int(max_packet_bytes, 'packet limit', 1)
        root = None
        try:
            root = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
            manifest_file = self._open(root, 'manifest.json')
            manifest_bytes = self._bytes(manifest_file, _MANIFEST_LIMIT)
            self._manifest_hash = hashlib.sha256(manifest_bytes).digest()
            self._manifest = _json(manifest_bytes)
            m = self._manifest
            if set(m) != {'format', 'format_version', 'alignment', 'index', 'packet_count',
                          'packs', 'matrices', 'metadata'}:
                raise ChunkContainerError('invalid manifest fields')
            if m['format'] != 'harpq-container' or _int(m['format_version'], 'version') != 2:
                raise ChunkContainerError('unsupported container version')
            if _int(m['alignment'], 'alignment') != 4096 or not isinstance(m['metadata'], dict):
                raise ChunkContainerError('invalid alignment/metadata')
            count = _int(m['packet_count'], 'record count', 1, _RECORD_LIMIT)
            self._layouts = {}
            catalog = m['matrices']
            if not isinstance(catalog, list) or not 1 <= len(catalog) <= _RECORD_LIMIT:
                raise ChunkContainerError('invalid matrix catalog')
            for entry in catalog:
                name = _id(entry['id'])
                if name in self._layouts or set(entry) != {'id', 'original_shape', 'padded_shape',
                    'tile_shape', 'group_size', 'total_stage_count', 'chunk_tile_columns', 'user'}:
                    raise ChunkContainerError('duplicate matrix or invalid catalog fields')
                layout = ChunkLayout(entry['original_shape'], entry['group_size'],
                                     entry['total_stage_count'], entry['chunk_tile_columns'])
                if _wire(entry['padded_shape']) != _wire(list(layout.padded_shape)) or (
                    _wire(entry['tile_shape']) != b'[128,128]' or not isinstance(entry['user'], dict)
                ):
                    raise ChunkContainerError('catalog geometry mismatch')
                self._layouts[name] = layout
            if sum(l.chunk_count for l in self._layouts.values()) > count:
                raise ChunkContainerError('catalog coverage exceeds record count')
            info = m['index']
            if set(info) != {'name', 'size', 'sha256'} or info['name'] != 'index.bin':
                raise ChunkContainerError('invalid index entry')
            _int(info['size'], 'index size', maximum=_INDEX_LIMIT)
            index_file = self._open(root, 'index.bin')
            self._verify(index_file, info)
            data = self._bytes(index_file, _INDEX_LIMIT)
            if len(data) < 16 or _HEADER.unpack_from(data) != (b'HARPQIDX', 2, 0, count):
                raise ChunkContainerError('invalid index header')
            records, cursor = [], 16
            for _ in range(count):
                if cursor + 4 > len(data):
                    raise ChunkContainerError('truncated index length')
                size, = struct.unpack_from('<I', data, cursor)
                cursor += 4
                if size > _MANIFEST_LIMIT or cursor + size > len(data):
                    raise ChunkContainerError('invalid record length')
                record = _json(data[cursor:cursor + size])
                if not isinstance(record.get('dependencies'), list):
                    raise ChunkContainerError('dependencies must be an array')
                records.append(PacketRecord.from_dict(record))
                cursor += size
            if cursor != len(data):
                raise ChunkContainerError('trailing index bytes')
            self.records = tuple(records)
            if trusted_demand_sha256 is not None:
                length = _DEMAND.size + 32*count
                table = self._bytes(self._open(root,'demand.sha256'), length)
                if (len(table)!=length or hashlib.sha256(table).hexdigest()!=trusted_demand_sha256 or
                        table[:_DEMAND.size]!=_DEMAND.pack(b'HQSHA001',self._manifest_hash,count)):
                    raise ChunkContainerError('untrusted or mismatched demand table')
                self._physical_hashes = {r.packet_id:table[44+32*i:76+32*i] for i,r in enumerate(records)}
            self._validate_records(root)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            self.close()
            raise ChunkContainerError('invalid v2 container: ' + str(error)) from error
        finally:
            if root is not None:
                os.close(root)

    @staticmethod
    def _signature(file):
        s = os.fstat(file.fileno())
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    def _open(self, root, name, missing_ok=False):
        try:
            descriptor = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK,
                                 dir_fd=root)
        except FileNotFoundError:
            if missing_ok:
                return None
            raise
        file = os.fdopen(descriptor, 'rb', buffering=0)
        self._files[name] = (file, self._signature(file))
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ChunkContainerError('container child must be regular')
        return file

    def _unchanged(self, name):
        file, identity = self._files[name]
        if self._closed or self._signature(file) != identity:
            raise ChunkContainerError('file changed after validation or reader closed')
        return file

    def _bytes(self, file, limit):
        if os.fstat(file.fileno()).st_size > limit:
            raise ChunkContainerError('metadata size limit exceeded')
        file.seek(0)
        data = file.read(limit + 1)
        if len(data) > limit:
            raise ChunkContainerError('metadata grew beyond size limit')
        return data

    def _verify(self, file, info):
        size = _int(info['size'], 'file size')
        digest = info['sha256']
        if not isinstance(digest, str) or len(digest) != 64 or any(
            c not in '0123456789abcdefABCDEF' for c in digest
        ):
            raise ChunkContainerError('invalid SHA-256')
        if os.fstat(file.fileno()).st_size != size:
            raise ChunkContainerError('file size mismatch')
        hasher = hashlib.sha256()
        file.seek(0)
        while block := file.read(65536):
            hasher.update(block)
        if hasher.hexdigest() != digest.lower():
            raise ChunkContainerError('SHA-256 mismatch')

    def _validate_records(self, root):
        self._by_key = {}
        by_pack = {'boot.pack': []}
        ids = set()
        for record in self.records:
            meta = record.metadata
            name = _id(meta['matrix_id'])
            layout = self.layout(name)
            stage = _int(record.stage, 'stage', maximum=layout.stage_count - 1)
            chunk = layout.chunk(meta['chunk_index'])
            if chunk.physical_bytes > self._packet_limit:
                raise ChunkContainerError('packet resource limit exceeded')
            user = meta['user']
            if not isinstance(user, dict) or _wire(dict(meta)) != _wire(
                _metadata(name, layout, chunk, stage, user)
            ):
                raise ChunkContainerError('chunk metadata disagrees with catalog')
            expected_id = _packet_id(name, stage, chunk.index)
            expected_dependencies = () if stage == 0 else (_packet_id(name, stage - 1, chunk.index),)
            if record.packet_id != expected_id or record.packet_id in ids or (
                record.optional != (stage > 0) or record.dependencies != expected_dependencies
            ):
                raise ChunkContainerError('invalid chunk identity/dependency/optionality')
            ids.add(record.packet_id)
            offset = _int(record.offset, 'offset')
            if offset % 4096 or record.length != chunk.logical_bytes or (
                offset + chunk.physical_bytes > 2**63 - 1
            ):
                raise ChunkContainerError('invalid chunk extent')
            self._by_key[name, stage, chunk.index] = record
            by_pack.setdefault(record.pack_name, []).append(record)
        for name, layout in self._layouts.items():
            for chunk in layout.chunks():
                if (name, 0, chunk.index) not in self._by_key:
                    raise ChunkContainerError('missing required base coverage')
        for (name, stage, index) in self._by_key:
            if stage and (name, stage - 1, index) not in self._by_key:
                raise ChunkContainerError('orphan residual dependency')
        packs = self._manifest['packs']
        if not isinstance(packs, list) or len(packs) != len(by_pack):
            raise ChunkContainerError('invalid manifest pack set')
        seen = set()
        for info in packs:
            name = info['name']
            if name not in by_pack or name in seen or set(info) != {'name', 'size', 'sha256'}:
                raise ChunkContainerError('noncanonical or duplicate pack')
            seen.add(name)
            size = _int(info['size'], 'pack size')
            digest = info['sha256']
            if not isinstance(digest, str) or len(digest) != 64 or any(
                c not in '0123456789abcdefABCDEF' for c in digest
            ):
                raise ChunkContainerError('invalid pack SHA-256')
            if size % 4096 or (name == 'boot.pack' and size != 0):
                raise ChunkContainerError('v2 requires padded packs and empty boot')
            end = 0
            for record in sorted(by_pack[name], key=lambda r: r.offset):
                physical = (record.length + 4095) // 4096 * 4096
                if (record.offset < end or record.offset + physical > size or
                        (self._physical_hashes is not None and record.offset!=end)):
                    raise ChunkContainerError('overlapping or out-of-bounds chunk extent')
                end = record.offset + physical
            file = self._open(root, name, missing_ok=name not in ('boot.pack', 'base.pack'))
            if self._physical_hashes is not None:
                if end!=size or (file is not None and os.fstat(file.fileno()).st_size!=size):
                    raise ChunkContainerError('incomplete demand extent coverage or wrong pack size')
            elif file is not None:
                self._verify(file, info)
        for name in self._files:
            self._unchanged(name)

    @property
    def manifest(self) -> dict:
        return copy.deepcopy(self._manifest)

    def build_demand_table(self, trusted_manifest_sha256: str) -> bytes:
        """Seal an eagerly validated, complete package. Hash the same bytes as the pack digest."""
        if self._physical_hashes is not None or self._manifest_hash.hex()!=trusted_manifest_sha256:
            raise ChunkContainerError('sealing requires the trusted manifest and eager verification')
        entries = [None]*len(self.records)
        for pack in self._manifest['packs']:
            name=pack['name']
            if name not in self._files:raise ChunkContainerError('cannot seal an incomplete pack set')
            file=self._unchanged(name);file.seek(0);total=0;whole=hashlib.sha256()
            rows=sorted((r.offset,i,r.length) for i,r in enumerate(self.records) if r.pack_name==name)
            for offset,i,length in rows:
                physical=(length+4095)//4096*4096
                if offset!=total:raise ChunkContainerError('uncovered bytes in demand pack')
                data=file.read(physical)
                if len(data)!=physical:raise ChunkContainerError('short physical packet')
                whole.update(data);entries[i]=hashlib.sha256(data).digest();total+=physical
            self._unchanged(name)
            if total!=pack['size'] or whole.hexdigest()!=pack['sha256']:
                raise ChunkContainerError('pack digest changed during sealing')
        return _DEMAND.pack(b'HQSHA001',self._manifest_hash,len(entries))+b''.join(entries)

    @property
    def layouts(self) -> Mapping[str, ChunkLayout]:
        return MappingProxyType(self._layouts)

    def layout(self, matrix_id: str) -> ChunkLayout:
        if matrix_id not in self._layouts:
            raise ChunkContainerError('unknown matrix ID')
        return self._layouts[matrix_id]

    def available(self, matrix_id: str, stage: int, chunk_index: int) -> bool:
        if self._closed:
            raise ChunkContainerError('reader closed')
        layout = self.layout(matrix_id)
        stage = _int(stage, 'stage', maximum=layout.stage_count - 1)
        layout.chunk(chunk_index)
        for previous in range(stage + 1):
            record = self._by_key.get((matrix_id, previous, chunk_index))
            if record is None or record.pack_name not in self._files:
                return False
        return True

    def read_chunk(self, matrix_id: str, stage: int, chunk_index: int) -> bytes:
        """Read one logical packet; runtime owns prefix admission and fallback."""
        if not self.available(matrix_id, stage, chunk_index):
            raise ChunkReadError('chunk unavailable')
        record = self._by_key[matrix_id, stage, chunk_index]
        file = self._unchanged(record.pack_name)
        try:
            file.seek(record.offset)
            physical=(record.length+4095)//4096*4096
            payload = file.read(physical if self._physical_hashes is not None else record.length)
        except OSError as error:
            raise ChunkReadError('chunk read failed') from error
        self._unchanged(record.pack_name)
        if self._physical_hashes is not None:
            if len(payload)!=physical or hashlib.sha256(payload).digest()!=self._physical_hashes[record.packet_id]:
                raise ChunkReadError('physical packet SHA-256 mismatch')
            payload=payload[:record.length]
        if len(payload) != record.length or self._checksum(payload) != record.crc32c:
            raise ChunkReadError('chunk length/CRC32C mismatch')
        return payload

    def close(self) -> None:
        for file, _ in self._files.values():
            file.close()
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
