"""Single-card, quality-only WSL replication profile (not a timing baseline)."""
from contextlib import contextmanager
import csv
import ctypes as ct
from pathlib import Path
import os
import re
import subprocess
import time
from uuid import UUID


# Exact trace bridge tested on this host; never infer trust from a supplied file.
TRACE_SHA = "1229284a1efa4b907bc536cbc6c5f4426ec3c3cb4f010ae58a5167f2a693a022"
PROFILE = "wsl2-4090-horizon-v1"
WINDOWS_SMI = "/mnt/c/Windows/System32/nvidia-smi.exe"
MAX_IDLE_MIB = 768


class _UtilizationPending(ValueError):
    """Only a numeric, nonzero utilization reading may be sampled again."""


def full_gpu(value):
    if not isinstance(value, str) or not re.fullmatch(
            r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value):
        raise ValueError("expected a full canonical GPU UUID, not an index or a list")
    return value


def check_snapshot(gpu, inventory, processes):
    full_gpu(gpu)
    rows = list(csv.reader(inventory.strip().splitlines(), skipinitialspace=True))
    if len(rows) != 1 or len(rows[0]) != 4:
        raise ValueError("incomplete or ambiguous Windows GPU inventory")
    uuid, name, used, active = rows[0]
    if (uuid != gpu or name != "NVIDIA GeForce RTX 4090" or
            not used.isdecimal() or int(used) > MAX_IDLE_MIB or
            not re.fullmatch(r"0|[1-9][0-9]?|100", active)):
        raise ValueError(f"selected 4090 not idle or not identifiable: {rows[0]}")
    for row in csv.reader(processes.strip().splitlines(), skipinitialspace=True):
        if len(row) != 2 or not row[1].isdecimal() or int(row[1]) < 1:
            raise ValueError("incomplete Windows GPU process telemetry")
        full_gpu(row[0])
        # Windows System is PID 4 on WDDM; this exception is never used for Linux PIDs.
        if row[0] == gpu and row[1] != "4":
            raise ValueError(f"selected GPU has an active process: {row[1]}")
    if active != "0":
        raise _UtilizationPending(f"selected GPU utilization has not settled: {active}%")
    return dict(uuid=uuid, name=name, used_mib=int(used), util_pct=int(active))


def verify_admission(gpu, samples):
    if not (isinstance(samples, list) and len(samples)==2 and all(
            isinstance(s,dict) and set(s)=={"name","uuid","used_mib","util_pct"} and
            s["uuid"]==gpu and s["name"]=="NVIDIA GeForce RTX 4090" and
            type(s["util_pct"]) is int and s["util_pct"]==0 and
            type(s["used_mib"]) is int and 0<=s["used_mib"]<=MAX_IDLE_MIB for s in samples)):
        raise ValueError("invalid per-worker GPU admission evidence")


def check_idle(gpu):
    def query(fields):
        # WSL interop may reject a Windows executable from a long translated UNC cwd.
        return subprocess.check_output([WINDOWS_SMI, "-i", full_gpu(gpu), fields,
            "--format=csv,noheader,nounits"], cwd="/",stdin=subprocess.DEVNULL,text=True, timeout=10)
    def sample():
        return check_snapshot(gpu, query("--query-gpu=uuid,name,memory.used,utilization.gpu"),
                              query("--query-compute-apps=gpu_uuid,pid"))
    pair = []
    for i in range(12):
        if i:
            time.sleep(0.5)
        try:
            pair.append(sample())
        except _UtilizationPending:
            pair.clear()
        if len(pair) == 2:
            return pair
    raise ValueError("selected GPU did not settle to two consecutive idle samples")


def verify_cuda_mask(gpu):
    """Check CUDA's logical ordinal 0, independently of Windows/NVML ordering."""
    if os.environ.get("CUDA_VISIBLE_DEVICES") != full_gpu(gpu):
        raise ValueError("CUDA_VISIBLE_DEVICES does not exactly match selected GPU")
    cuda = ct.CDLL("libcuda.so.1")
    count, device, raw = ct.c_int(), ct.c_int(), (ct.c_ubyte * 16)()
    if (cuda.cuInit(0) or cuda.cuDeviceGetCount(ct.byref(count)) or count.value != 1
            or cuda.cuDeviceGet(ct.byref(device), 0) or cuda.cuDeviceGetUuid(ct.byref(raw), device)
            or "GPU-" + str(UUID(bytes=bytes(raw))) != gpu):
        raise ValueError("CUDA ordinal 0 is not the single selected physical GPU")
    return gpu


@contextmanager
def gpu_lock(gpu, directory=None):
    import fcntl
    root = directory if directory is not None else Path.home()/".cache"/"harpq-gpu-locks"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root/full_gpu(gpu)).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
