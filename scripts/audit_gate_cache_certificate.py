"""Can rearranging HARP's 210 MiB native-stage cache improve its byte frontier?"""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path


def certify(frames, capacity, warm_hits):
    """Relax whole frames to fractions. If the witness attains the bound, it is optimal."""
    if not frames or capacity <= 0 or warm_hits <= 0:
        raise ValueError("invalid frame pool or cache window")
    if any(r <= 0 or w <= 0 for r, w, _ in frames):
        raise ValueError("invalid frame size")
    ratio = max(Fraction(w, r) for r, w, _ in frames)
    used = sum(r for r, _, kept in frames if kept)
    saved = sum(w for _, w, kept in frames if kept)
    if used != capacity or saved != ratio * capacity:
        raise ValueError("original placement does not attain the relaxed upper bound")
    return {"best_density": [ratio.numerator, ratio.denominator],
            "resident_bytes": used, "wire_per_warm_hit": saved,
            "saved_across_warm_hits": warm_hits * saved}


def read_pinned(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed receipt: {path.name}")
    return json.loads(data)


def audit(root):
    brief = read_pinned(root / "census-verified.json",
                        "5db53a63c6ef20f05bd93c558d724e2dea1f00331131b1d94ac3d90b7db02f43")
    frontier = read_pinned(root / "frontier.json",
                           "a27c66343483f89bb53d97be8b4ad0dbc260aa26eeb76aa92040169cccefe52d")
    records = read_pinned(root / "census.json", brief["receipt"])["records"]
    if [r["k"] for r in records] != list(range(448)):
        raise ValueError("incomplete population")
    frames = []
    for r in records:
        p, m, t, _ = r["lengths"]
        frames.extend([(16 * 163840, p, False), (16 * 69632, m, False)])
        if bool(t) != (r["k"] // 14 % 2 == 0):
            raise ValueError("invalid terminal membership")
        if t:
            frames.append((16 * 61440, t, True))
    cert = certify(frames, 210 << 20, 3)
    terminal_sum = sum(w for _, w, kept in frames if kept)
    full_if_no_cache = brief["price"]["total"][0] + 3 * terminal_sum
    full = full_if_no_cache - cert["saved_across_warm_hits"]
    floor = full - 5 * terminal_sum
    if (full, floor) != (frontier["full"], frontier["low_window_floor"]):
        raise ValueError("independent cache bound disagrees with the frontier")
    return dict(cert, native_stage_frames=len(frames), retained=sum(k for _, _, k in frames),
                full_floor=full, all_low_omission_floor=floor)


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd()), sort_keys=True))
