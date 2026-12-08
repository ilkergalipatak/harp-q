"""G45: Real WSL2 ext4 O_DIRECT HQSP0001 streaming pack + fault-injection proof on Mistral-7B Layer 0.

Packs all 7 real Mistral-7B Layer-0 BF16 linear matrices (q/k/v/o/gate/up/down = 218,103,808 weights)
into a 4096B-aligned HQSP0001 directory on Linux ext4, audits exact aligned disk overhead vs GGUF Q4_K_M,
reads back via REAL O_DIRECT + mmap page-aligned preadv, verifies bit-exact reconstruction & C++17 native
parity across p1..p4, and verifies missing-optional-packet fallback and 1-bit disk tamper rejection.
"""
import argparse
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np
from safetensors import safe_open

from harpq.hadamard_rotation import DEFAULT_RHT_SEED, rht128_signs
from harpq.integrity import ChecksumMismatchError, sha256_file as digest
from harpq.symmetric_pack import ALIGNMENT, SymmetricPackReader, write_symmetric_pack
from harpq.symmetric_progressive import quantize_symmetric_progressive

LAYER0_MATRICES = (
    ("model.layers.0.self_attn.q_proj.weight", "Q4_K"),
    ("model.layers.0.self_attn.k_proj.weight", "Q4_K"),
    ("model.layers.0.self_attn.v_proj.weight", "Q6_K"),
    ("model.layers.0.self_attn.o_proj.weight", "Q4_K"),
    ("model.layers.0.mlp.gate_proj.weight", "Q4_K"),
    ("model.layers.0.mlp.up_proj.weight", "Q4_K"),
    ("model.layers.0.mlp.down_proj.weight", "Q6_K"),
)


def load_bf16(model_dir: Path, name: str) -> np.ndarray:
    for shard in sorted(model_dir.glob("model-*-of-*.safetensors")):
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            if name in f.keys():
                return f.get_tensor(name).float().numpy()
    raise KeyError(name)


def gguf_bytes_for(shape: tuple[int, int], kind: str) -> int:
    n = shape[0] * shape[1]
    assert n % 256 == 0
    return (n // 256) * (144 if kind == "Q4_K" else 210)


def check_cpp_parity(probe: Path, q, x: np.ndarray, prefix: int) -> float:
    rows, cols = q.original_shape
    pad_r, pad_c = q.padded_shape
    expected = q.matmul(x, prefix).astype(np.float32)
    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        fp = Path(tf.name)
    try:
        with fp.open("wb") as f:
            f.write(struct.pack("<7Q", rows, cols, pad_r, pad_c, int(q.rotated), q.stage_count, prefix))
            if q.rotated:
                f.write(rht128_signs(pad_c, q.seed).astype(np.int8).tobytes())
            for st in q.stages:
                f.write(struct.pack("<Q", len(st.packed_codes)))
                f.write(st.packed_codes)
                if st.scales is None:
                    f.write(struct.pack("<Q", 0))
                else:
                    raw_u16 = np.ascontiguousarray(st.scales, dtype="<f2").view("<u2").reshape(-1)
                    f.write(struct.pack("<Q", raw_u16.size))
                    f.write(raw_u16.tobytes())
            f.write(np.ascontiguousarray(x, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(expected, dtype="<f4").tobytes())
        res = subprocess.run([str(probe), "--verify-fixture", str(fp)], check=True, capture_output=True, text=True)
        for tok in res.stdout.split():
            if tok.startswith("max_abs="):
                return float(tok.split("=")[1])
        raise RuntimeError(res.stdout)
    finally:
        fp.unlink(missing_ok=True)


def run(a):
    t0 = time.perf_counter()
    pack_dir = a.work_dir / "pack_l00"
    if pack_dir.exists():
        shutil.rmtree(pack_dir)

    quantized = {}
    gguf_total = 0
    total_weights = 0
    for name, kind in LAYER0_MATRICES:
        w = load_bf16(a.model_dir, name)
        total_weights += w.size
        gguf_total += gguf_bytes_for(w.shape, kind)
        quantized[name] = quantize_symmetric_progressive(
            w, mode="nested", rotated=True, seed=DEFAULT_RHT_SEED, stage_count=4
        )
        print(f"quantized {name} {w.shape} ({time.perf_counter()-t0:.1f}s)", flush=True)

    manifest = write_symmetric_pack(pack_dir, quantized, metadata={"layer": 0, "model": "Mistral-7B-v0.1"})
    meta_overhead = (pack_dir / "index.bin").stat().st_size + (pack_dir / "manifest.json").stat().st_size
    for fname in manifest["stage_files"]:
        sz = (pack_dir / fname).stat().st_size
        assert sz % ALIGNMENT == 0, f"{fname} not 4096B aligned"

    # Compute exact aligned disk bytes for p2-everywhere and q4tier (p3 on v_proj + down_proj)
    reader = SymmetricPackReader(pack_dir, use_odirect=True)
    disk_p1 = 0
    disk_p2 = 0
    disk_q4tier = 0
    disk_p4 = 0
    odirect_reads = 0
    for name, kind in LAYER0_MATRICES:
        disk_p1 += reader.records[(name, 0)].aligned_bytes
        disk_p2 += sum(reader.records[(name, s)].aligned_bytes for s in (0, 1))
        tier_p = 3 if kind == "Q6_K" else 2
        disk_q4tier += sum(reader.records[(name, s)].aligned_bytes for s in range(tier_p))
        disk_p4 += sum(reader.records[(name, s)].aligned_bytes for s in range(4))

        # Full O_DIRECT streaming verification across all 4 prefixes
        loaded, rep = reader.load_matrix(name, requested_prefix=4, strict=True)
        assert rep.used_odirect is True, "expected real Linux O_DIRECT read"
        assert rep.achieved_prefix == 4 and rep.read_calls == 4 and rep.rejected_stages == ()
        odirect_reads += rep.read_calls
        for p in (1, 2, 3, 4):
            assert np.array_equal(loaded.dequantize(p), quantized[name].dequantize(p))

    # C++17 native parity on real O_DIRECT-loaded Mistral-7B q_proj & gate_proj
    cpp_parity = {}
    if a.cpp_probe:
        rng = np.random.default_rng(45)
        for name in ("model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.gate_proj.weight"):
            loaded, rep = reader.load_matrix(name, requested_prefix=4, strict=True)
            assert rep.used_odirect is True
            x = rng.normal(0.0, 1.0, size=(loaded.original_shape[1],)).astype(np.float32)
            cpp_parity[name] = {f"p{p}": check_cpp_parity(a.cpp_probe, loaded, x, p) for p in (1, 2, 3, 4)}
            print(f"O_DIRECT -> C++17 parity OK for {name}: {cpp_parity[name]}", flush=True)

    # Fault-injection on isolated copy of pack_l00
    fault_dir = a.work_dir / "pack_l00_fault"
    if fault_dir.exists():
        shutil.rmtree(fault_dir)
    shutil.copytree(pack_dir, fault_dir)
    target = "model.layers.0.self_attn.q_proj.weight"

    # Fault 1: delete refine-2.pack -> O_DIRECT fallback cleanly achieves p2
    (fault_dir / "refine-2.pack").unlink()
    f_reader = SymmetricPackReader(fault_dir, use_odirect=True)
    m_p2, r_p2 = f_reader.load_matrix(target, requested_prefix=4, strict=False)
    assert r_p2.used_odirect is True and r_p2.achieved_prefix == 2
    assert np.array_equal(m_p2.dequantize(2), quantized[target].dequantize(2))

    # Fault 2: flip 1 bit in refine-1.pack payload for target -> strict raises, resilient falls back to p1
    rec1 = f_reader.records[(target, 1)]
    r1_path = fault_dir / rec1.file_name
    with r1_path.open("r+b") as f:
        f.seek(rec1.offset + 128)
        b = f.read(1)
        f.seek(rec1.offset + 128)
        f.write(bytes([b[0] ^ 0x01]))
    strict_caught = False
    try:
        f_reader.load_matrix(target, requested_prefix=2, strict=True)
    except ChecksumMismatchError:
        strict_caught = True
    assert strict_caught
    m_p1, r_p1 = f_reader.load_matrix(target, requested_prefix=4, strict=False)
    assert r_p1.used_odirect is True and r_p1.achieved_prefix == 1 and r_p1.rejected_stages[0][0] == 1
    assert np.array_equal(m_p1.dequantize(1), quantized[target].dequantize(1))

    # Fault 3: delete refine-1.pack -> standalone base p1 executes cleanly
    r1_path.unlink()
    m_base, r_base = f_reader.load_matrix(target, requested_prefix=4, strict=False)
    assert r_base.used_odirect is True and r_base.achieved_prefix == 1
    assert np.array_equal(m_base.dequantize(1), quantized[target].dequantize(1))

    # Fault 4: corrupt 1 bit in base.pack -> MUST ALWAYS raise even when strict=False
    rec0 = f_reader.records[(target, 0)]
    b0_path = fault_dir / rec0.file_name
    with b0_path.open("r+b") as f:
        f.seek(rec0.offset + 128)
        b = f.read(1)
        f.seek(rec0.offset + 128)
        f.write(bytes([b[0] ^ 0x01]))
    base_caught = False
    try:
        f_reader.load_matrix(target, requested_prefix=1, strict=False)
    except ChecksumMismatchError:
        base_caught = True
    assert base_caught

    # Clean up large temporary packs so WSL disk stays lean
    shutil.rmtree(fault_dir)
    shutil.rmtree(pack_dir)

    receipt = {
        "layer": 0,
        "matrices": len(LAYER0_MATRICES),
        "total_weights": total_weights,
        "alignment_bytes": ALIGNMENT,
        "index_and_manifest_bytes": meta_overhead,
        "gguf_q4km_layer0_bytes": gguf_total,
        "hqsp_aligned_disk_bytes": {
            "p1_base": disk_p1,
            "p2_uniform": disk_p2,
            "q4tier_aligned_plus_meta": disk_q4tier + meta_overhead,
            "p4_full": disk_p4,
        },
        "disk_savings_vs_gguf_q4km_pct": round(((disk_q4tier + meta_overhead) - gguf_total) / gguf_total * 100.0, 3),
        "odirect_verified_reads": odirect_reads,
        "cpp17_native_parity_max_abs": cpp_parity,
        "fault_injection": {
            "missing_refine2_fallback_to_p2": True,
            "tampered_refine1_strict_rejected": strict_caught,
            "tampered_refine1_resilient_fallback_to_p1": True,
            "missing_refine1_standalone_base_p1": True,
            "tampered_base_always_rejected": base_caught,
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(receipt, indent=2, sort_keys=True))
    print(json.dumps(receipt, indent=2, sort_keys=True), flush=True)
    print("G45_ODIRECT_VERIFICATION=ALL_PASSED", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cpp-probe", type=Path, default=None)
    if not __debug__:
        raise RuntimeError("assertions required")
    run(ap.parse_args())
