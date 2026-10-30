#!/usr/bin/env python3
"""Exercise the native reader against actual Python-written v1 containers."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harpq.container import ContainerReader, write_container
from harpq.matrix_codec import matrix_to_packets
from harpq.quantization import progressive_matmul, quantize_progressive


def fixture(path: Path):
    packets, matrices, samples = [], {}, {}
    for name, shape in [("a:katman/İ", (3, 129)), ("z", (129, 7))]:
        r, c = np.indices(shape)
        weights = ((r * 17 + c * 11) % 31 - 15).astype(np.float32) / 8
        matrix = quantize_progressive(weights, group_size=32)
        x = ((np.arange(shape[1]) * 7 % 23 - 11) / 8).astype(np.float32)
        bias = (np.arange(shape[0]) % 7 / 16).astype(np.float32)
        packets.extend(matrix_to_packets(name, matrix, metadata={"label": "Türkçe", "nested": [None, True, 3]}))
        matrices[name] = matrix
        samples[name] = {"input": x.tolist(), "bias": bias.tolist()}
    write_container(path, packets, metadata={"samples": samples, "label": "round trip"})
    return matrices, samples


def update_manifest(path, change):
    manifest = json.loads((path / "manifest.json").read_text())
    change(manifest)
    (path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False))


def update_index(path, change):
    records = [r.to_dict() for r in ContainerReader(path).records]
    change(records)
    data = bytearray(struct.pack("<8sHHI", b"HARPQIDX", 1, 0, len(records)))
    for record in records:
        encoded = json.dumps(record, ensure_ascii=False).encode()
        data += struct.pack("<I", len(encoded)) + encoded
    (path / "index.bin").write_bytes(data)
    index_digest(path)


def index_digest(path):
    data = (path / "index.bin").read_bytes()
    update_manifest(path, lambda m: m["index"].update(size=len(data), sha256=hashlib.sha256(data).hexdigest()))


def pack_digest(path, name):
    data = (path / name).read_bytes()
    def change(m):
        for pack in m["packs"]:
            if pack["name"] == name:
                pack.update(size=len(data), sha256=hashlib.sha256(data).hexdigest())
    update_manifest(path, change)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--gpu", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="harpq-container-", dir=os.environ.get("HARPQ_DIRECT_IO_TEST_DIR")) as scratch:
        scratch = Path(scratch)
        cases = 0
        def invoke(path):
            return subprocess.run([str(args.probe.resolve()), str(path)], capture_output=True, text=True, timeout=30)
        def success(label, mutation=lambda p: None, available=4, indexed=4, runtime_cut=None):
            nonlocal cases
            path = scratch / label
            matrices, samples = fixture(path)
            mutation(path)
            completed = invoke(path)
            if args.gpu and completed.returncode == 77:
                print(completed.stderr, file=sys.stderr)
                raise SystemExit(77)
            assert completed.returncode == 0, (label, completed.stderr)
            result = json.loads(completed.stdout)
            reference = ContainerReader(path)
            assert result["manifest"] == reference.manifest.to_dict()
            assert result["records"] == [r.to_dict() for r in reference.records]
            for name, matrix in matrices.items():
                assert result["matrices"][name]["available"] == [i < available for i in range(indexed)]
                sample = samples[name]
                cut = (runtime_cut or {}).get(name, available)
                if args.gpu:
                    np.testing.assert_allclose(result["matrices"][name]["no_bias"],
                        progressive_matmul(sample["input"], matrix, prefix=1), atol=2e-4, rtol=2e-4)
                for prefix in range(1, 5):
                    expected = progressive_matmul(sample["input"], matrix, prefix=min(prefix, available, cut), bias=sample["bias"])
                    np.testing.assert_allclose(result["matrices"][name]["prefixes"][prefix - 1], expected, atol=2e-4, rtol=2e-4)
                    if args.gpu:
                        service = result["matrices"][name]["services"][prefix - 1]
                        effective = min(prefix, available, cut)
                        failed_read = int(cut < min(prefix, available))
                        records = [r for r in reference.records if r.metadata["matrix_id"] == name][:effective]
                        assert service["prefix"] == effective and service["reads"] == effective + failed_read
                        assert service["logical_bytes"] == sum(r.length for r in records)
                        assert service["physical_bytes"] == (effective + failed_read) * ((records[0].length + 4095) // 4096 * 4096)
                        assert service["pool_capacity"] == (records[0].length + 4095) // 4096 * 4096
                        assert service["stop"] == (2 if failed_read else 0 if effective == prefix else 1)
            cases += 1
        def failure(label, mutation, error):
            nonlocal cases
            path = scratch / label
            fixture(path)
            mutation(path)
            completed = invoke(path)
            assert completed.returncode == 1 and error in completed.stderr, (label, completed.returncode, completed.stderr)
            cases += 1
        success("normal")
        success("numeric-boundaries", lambda p: update_manifest(p, lambda m: m["metadata"].update(
            low=-(2**63), high=2**64-1, finite=1e200, text='\\"123456789012345678901234567890')))
        def indexed_prefix(path):
            update_index(path, lambda records: records.__setitem__(slice(None), [r for r in records if r["stage"] < 2]))
            update_manifest(path, lambda m: m.update(packet_count=4, packs=[p for p in m["packs"] if p["name"] not in ("refine-2.pack", "refine-3.pack")]))
        success("indexed-prefix", indexed_prefix, available=2, indexed=2)
        for stage in range(1, 4):
            success(f"missing-{stage}", lambda p, s=stage: (p / f"refine-{s}.pack").unlink(), available=stage)
        failure("missing-base", lambda p: (p / "base.pack").unlink(), "cannot open")
        failure("missing-boot", lambda p: (p / "boot.pack").unlink(), "cannot open")
        failure("index-sha", lambda p: (p / "index.bin").write_bytes((p / "index.bin").read_bytes().replace(b"stage", b"xtage", 1)), "SHA-256")
        failure("pack-sha", lambda p: (p / "refine-1.pack").write_bytes(b"x" + (p / "refine-1.pack").read_bytes()[1:]), "SHA-256")
        for label, key, value, error in [
            ("unaligned", "offset", 1, "extent"),
            ("negative", "offset", -1, "negative"),
            ("bool-length", "length", True, "integer"),
            ("huge-length", "length", 2**63, "range"),
            ("overflow", "offset", 2**63 - 4096, "extent"),
            ("crc-range", "crc32c", 2**32, "CRC32C"),
            ("bad-pack", "pack", "../base.pack", "noncanonical"),
            ("optional-base", "optional", True, "optionality"),
            ("bad-dependency", "dependencies", ["z:stage:3"], "dependency"),
            ("wrong-id", "id", "different", "identity"),
        ]:
            failure(label, lambda p, k=key, v=value: update_index(p, lambda r: r[0].update({k: v})), error)
        failure("overlap", lambda p: update_index(p, lambda r: r[1].update(offset=0)), "overlapping")
        failure("duplicate-id", lambda p: update_index(p, lambda r: r[1].update(id=r[0]["id"])), "duplicate packet")
        failure("unknown-field", lambda p: update_index(p, lambda r: r[0].update(extra=1)), "index fields")
        failure("geometry", lambda p: update_index(p, lambda r: r[0]["metadata"].update(group_size=0)), "geometry")
        failure("shape-overflow", lambda p: update_index(p, lambda r: r[0]["metadata"].update(padded_shape=[2**62, 2**62])), "overflow")
        failure("scale-shape", lambda p: update_index(p, lambda r: r[0]["metadata"].update(scale_shape=[1, 2, 128, 3])), "shape")
        failure("stage-mismatch", lambda p: update_index(p, lambda r: r[2]["metadata"].update(group_size=64)), "disagreement")
        failure("count", lambda p: update_manifest(p, lambda m: m.update(packet_count=100001)), "packet count")
        failure("version", lambda p: update_manifest(p, lambda m: m.update(format_version=True)), "integer")
        failure("pack-set", lambda p: update_manifest(p, lambda m: m["packs"].append(dict(m["packs"][0]))), "duplicate manifest")
        def index_bytes(path, value):
            (path / "index.bin").write_bytes(value)
            index_digest(path)
        failure("index-short", lambda p: index_bytes(p, b"HARPQIDX"), "index header")
        failure("index-utf8", lambda p: index_bytes(p, (p / "index.bin").read_bytes()[:20] + b"\xff" + (p / "index.bin").read_bytes()[21:]), "JSON")
        failure("index-tail", lambda p: index_bytes(p, (p / "index.bin").read_bytes() + b"x"), "trailing")
        failure("index-length", lambda p: index_bytes(p, (p / "index.bin").read_bytes()[:16] + struct.pack("<I", 2**32-1)), "record length")
        def duplicate_json(path):
            text = json.dumps(json.loads((path / "manifest.json").read_text()), separators=(",", ":"))
            anchor = '"packet_count":8'
            assert anchor in text
            (path / "manifest.json").write_text(text.replace(anchor, anchor + "," + anchor))
        failure("duplicate-json", duplicate_json, "duplicate JSON")
        failure("nonfinite", lambda p: update_manifest(p, lambda m: m["metadata"].update(bad=float("nan"))), "JSON")
        failure("lossy-integer", lambda p: update_manifest(p, lambda m: m["metadata"].update(big=2**100+1)), "integer precision")
        def deep(path):
            value = 0
            for _ in range(70):
                value = [value]
            update_manifest(path, lambda m: m["metadata"].update(deep=value))
        failure("depth", deep, "nesting")
        failure("manifest-limit", lambda p: (p / "manifest.json").write_bytes(b" " * (16 * 1024 * 1024 + 1)), "limit")
        for name in ["manifest.json", "index.bin", "base.pack"]:
            def symlink(path, name=name):
                target = path / name
                target.rename(path / "saved")
                target.symlink_to("saved")
            failure("symlink-" + name, symlink, "cannot open")
        def fifo(path):
            (path / "base.pack").unlink()
            os.mkfifo(path / "base.pack")
        failure("fifo", fifo, "regular file")
        def damaged_payload(path, byte):
            data = bytearray((path / "base.pack").read_bytes())
            data[byte] ^= 0x40
            (path / "base.pack").write_bytes(data)
            pack_digest(path, "base.pack")
        failure("packet-crc", lambda p: damaged_payload(p, 20), "CRC32C")
        def optional_crc(path):
            update_index(path, lambda records: records[4].update(crc32c=records[4]["crc32c"] ^ 1))
        if args.gpu:
            success("optional-crc", optional_crc, runtime_cut={"a:katman/İ": 2})
        else:
            failure("optional-crc", optional_crc, "CRC32C")
        def legacy(path):
            reference = ContainerReader(path)
            for pack in reference.manifest.packs:
                end = max((r.offset + r.length for r in reference.records if r.pack_name == pack.name), default=0)
                (path / pack.name).write_bytes((path / pack.name).read_bytes()[:end])
                pack_digest(path, pack.name)
        if args.gpu:
            failure("legacy", legacy, "buffered-only legacy extent")
        else:
            success("legacy", legacy)
        # A descriptor retained by the reader must not accept later in-place changes.
        path = scratch / "post-validation-change"
        fixture(path)
        with subprocess.Popen([str(args.probe.resolve()), str(path), "--gate"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as process:
            try:
                assert process.stdout.readline() == "READY\n"
                data = bytearray((path / "base.pack").read_bytes())
                data[-1] ^= 1  # Padding: packet CRC cannot detect this change.
                (path / "base.pack").write_bytes(data)
                output, error = process.communicate("continue\n", timeout=30)
                assert process.returncode == 1 and "file changed" in error, (output, error)
                cases += 1
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate()
    print(f"native container {'GPU' if args.gpu else 'CPU'}: {cases} contract cases passed")


if __name__ == "__main__":
    main()
