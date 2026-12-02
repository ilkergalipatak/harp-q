"""Research MBL1 admission: only absent optional files may degrade."""
from hashlib import sha256
import os
import stat

MISTRAL_BYTES=12288+224*65536


def repair_decision(same_history, scores_identical):
    if not same_history:return 'needs-matched-input-control'
    return 'no-repair-needed' if scores_identical else 'test-repair'


def decode_events(repair):
    return [(0,False),(16,False),(17,False),(18,False)]+([(17,True),(18,True)] if repair else [])+[(19,False)]


def replay_id(fed, position):
    if len(fed)!=19 or position not in (17,18):raise ValueError('can only replay the consumed two-token suffix')
    return [fed[position]]


def decode_side(ordinary, window, start):
    """Registered four-step diagnostic; never substitute model inputs or clear KV."""
    if start not in (0,16,17,18,19):raise ValueError('unregistered decode position')
    return window if start in (17,18) else ordinary


def lower_only(enabled, bodies, reads):
    # fetch returns this pair on ENOENT for a nonempty selection. Integrity
    # and short-read errors raise before this point; never mask a partial read.
    return enabled and not bodies and not reads


def inventory(root, catalog, size, mode):
    """Catalog must already be digest-bound. Selected frames are verified by fetch()."""
    if mode not in ('whole','selected') or type(size)!=int or size<=0:raise ValueError('invalid admission')
    present=[];scanned=0
    for n in sorted(catalog):
        p=root/(n+'.mbl1')
        try:st=p.lstat()
        except FileNotFoundError:
            if mode=='selected':continue
            raise
        if not stat.S_ISREG(st.st_mode) or st.st_size!=size:raise ValueError('invalid optional file')
        if mode=='whole':
            digest=sha256();total=0
            with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),'rb') as f:
                opened=os.fstat(f.fileno())
                if (opened.st_dev,opened.st_ino)!=(st.st_dev,st.st_ino):raise ValueError('file changed during admission')
                for block in iter(lambda:f.read(1<<20),b''):
                    digest.update(block);total+=len(block)
            if total!=size or digest.hexdigest()!=catalog[n]['sha']:raise ValueError('changed sidecar')
            scanned+=total
        present.append(n)
    return present,scanned
