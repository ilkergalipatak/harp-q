"""Swap-disabled, bounded observer for a single predeclared Mistral experiment.

Only digests and scalar error summaries persist. No raw KV file or memory map.
"""
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import struct

import numpy as np


ARMS = ('oracle', 'native.0', 'native.1')


def compare(ref, actual):
    if len(ref) != len(actual) or not len(ref) or len(ref) % 4:
        raise ValueError('invalid FP32 tensor')
    a, b = (np.frombuffer(buf, dtype='<f4') for buf in (ref, actual))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError('nonfinite KV')
    return ref == actual, bool(np.allclose(b, a, rtol=.002, atol=.002)), float(np.max(np.abs(a-b)))


def receive(conn, size):
    data = bytearray(size)
    view = memoryview(data)
    while view:
        count = conn.recv_into(view)
        if not count:
            raise EOFError('short KV frame')
        view = view[count:]
    return data


def guard():
    group = next(line[3:] for line in Path('/proc/self/cgroup').read_text().splitlines() if line.startswith('0::'))
    cg = Path('/sys/fs/cgroup') / group.lstrip('/')
    if not cg.name.endswith('.scope') or (cg/'memory.swap.max').read_text().strip() != '0':
        raise RuntimeError('KV observer must run in a swap-disabled scope')
    if resource.getrlimit(resource.RLIMIT_CORE)[0] != 0:
        raise RuntimeError('core dumps must be disabled')
    return cg


def addr():
    return '\0' + os.environ['KV_OBSERVER']


def peer(conn):
    _, uid, _ = struct.unpack('3i', conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
    if uid != os.getuid():
        raise PermissionError('unexpected observer peer')


def client(arm):
    guard()
    if arm not in ARMS:
        raise ValueError(arm)
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        conn.settimeout(180)
        conn.connect(addr())
        peer(conn)
        conn.sendall(arm.encode('ascii').ljust(8))
        return conn
    except BaseException:
        conn.close()
        raise


def serve():
    cg = guard()
    root = Path.cwd()
    gold, rows = {}, {}
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.settimeout(240)
        listener.bind(addr()); listener.listen(1)
        (root/'observer.ready').touch(exist_ok=False)
        for arm in ARMS:
            conn, _ = listener.accept()
            with conn:
                conn.settimeout(180); peer(conn)
                if receive(conn,8) != arm.encode('ascii').ljust(8):
                    raise ValueError('unexpected arm')
                rows[arm] = []
                for j in range(9):
                    digest = hashlib.sha256()
                    upstream, close, largest = True, True, 0.
                    for i in range(64):  # all keys, then all values
                        data = receive(conn, 8*(16+j)*128*4)
                        digest.update(data)
                        if arm == 'oracle':
                            gold[j,i] = data
                        exact, ok, delta = compare(gold[j,i], data)
                        if i%32 <= 16:
                            upstream &= exact
                        close &= ok
                        largest = max(largest, delta)
                    rows[arm].append(dict(digest=digest.hexdigest(),upstream=upstream,close=close,max_abs=largest))
                    conn.sendall(b'K')
                if conn.recv(1):
                    raise ValueError('extra KV frame')
    summary = dict(arms=rows, scope=cg.name, swap=0, peak=int((cg/'memory.peak').read_text()),
                   reference_bytes=sum(map(len,gold.values())))
    with (root/'ram-kv.json').open('x') as f:
        json.dump(summary,f,sort_keys=True,allow_nan=False)


if __name__ == '__main__':
    serve()
