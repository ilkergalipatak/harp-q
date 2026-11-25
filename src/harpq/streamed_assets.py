"""Offline v2 combination: copy one logical packet at a time, never refit weights."""
from contextlib import ExitStack
from pathlib import Path
import hashlib
import struct

from .chunk_container import (ChunkedContainerReader, ChunkContainerError, _HEADER,
                              _INDEX_LIMIT, _MANIFEST_LIMIT, _RECORD_LIMIT, _wire)
from .container import pack_name_for_stage
from .integrity import crc32c, sha256_file


def merge_containers(sources, destination, *, checksum=crc32c):
    if not sources:
        raise ValueError('no projection sources')
    destination = Path(destination)
    destination.mkdir(mode=0o700)
    names = ['boot.pack', *(pack_name_for_stage(s) for s in range(4))]
    catalog, metadata, logical = [], {}, {}
    count = 0
    with ExitStack() as stack:
        packs = {n: stack.enter_context((destination/n).open('xb')) for n in names}
        index = stack.enter_context((destination/'index.bin').open('xb'))
        index.write(bytes(_HEADER.size))
        for name, path in sorted(sources.items()):
            with ChunkedContainerReader(path, max_packet_bytes=262144, checksum=checksum) as reader:
                layout = reader.layout(name)
                if (set(reader.layouts) != {name} or layout.stage_count != 4 or
                        len(reader.records) != 4 * layout.chunk_count):
                    raise ChunkContainerError('incomplete or unexpected projection')
                catalog.extend(reader.manifest['matrices'])
                metadata[name] = reader.manifest['metadata']
                for r in reader.records:
                    data = reader.read_chunk(name, r.stage, r.metadata['chunk_index'])
                    logical[r.packet_id] = hashlib.sha256(data).digest()
                    stream = packs[r.pack_name]
                    encoded = _wire(r.to_dict() | {'offset':stream.tell()})
                    count += 1
                    if count > _RECORD_LIMIT or index.tell()+4+len(encoded) > _INDEX_LIMIT:
                        raise ChunkContainerError('combined index exceeds v2 limits')
                    index.write(struct.pack('<I',len(encoded)) + encoded)
                    stream.write(data)
                    stream.write(bytes(-len(data) % 4096))
        size = index.tell()
        index.seek(0)
        index.write(_HEADER.pack(b'HARPQIDX',2,0,count))
    manifest = dict(format='harpq-container',format_version=2,alignment=4096,
        index=dict(name='index.bin',size=size,sha256=sha256_file(destination/'index.bin')),
        packet_count=count, matrices=catalog, metadata={'source_metadata':metadata},
        packs=[dict(name=n,size=(destination/n).stat().st_size,sha256=sha256_file(destination/n)) for n in names])
    encoded = _wire(manifest)
    if len(encoded) > _MANIFEST_LIMIT:
        raise ChunkContainerError('combined manifest exceeds v2 limits')
    # Independently read back each relocated extent before publishing the manifest.
    with ExitStack() as stack:
        packs = {n: stack.enter_context((destination/n).open('rb')) for n in names}
        import json
        with (destination/'index.bin').open('rb') as index:
            index.seek(_HEADER.size)
            for _ in range(count):
                length, = struct.unpack('<I',index.read(4))
                r = json.loads(index.read(length))
                f = packs[r['pack']]
                f.seek(r['offset'])
                if hashlib.sha256(f.read(r['length'])).digest() != logical.pop(r['id']):
                    raise ChunkContainerError('relocated packet differs')
    if logical:
        raise ChunkContainerError('missing relocated packet')
    with (destination/'manifest.json').open('xb') as f:
        f.write(encoded)
    return manifest
