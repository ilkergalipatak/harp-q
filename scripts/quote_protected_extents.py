"""Read two authenticated G19 traces, without opening weights or consulting quality."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from paid_extents import quote


def checked(path,pin):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=pin:
        raise ValueError("incorrect historical read trace")
    return json.loads(raw)


def run(base):
    traces={
        "split": checked(base/"reads.json","0c4190d32ed75a115517091f042d9a7e29dfde26170ce7ab2a8cc7c7140358b6"),
        "seekable": checked(base/"control/seek-reads.json","fc7aebb421a920b946e4b85d8fb5f1242ebe407a55fe0a4596549af0fbd17131")}
    bills=checked(base/"control/summary.json","811e0e98d0307904d6fbe15aae8f0f6364a71c5c4c82f1540ed7ff760f4d79f8")
    result={}
    for arm,rows in traces.items():
        result[arm]=[quote(t,arm,14,8<<20) for t in rows]
        for r,b in zip(result[arm],bills["rows"],strict=True):
            if r["bytes"]!=b["split_file" if arm=="split" else "seek_file"]:
                raise ValueError("logical coverage changed")
    return dict(arms=result,cap=8<<20,positions=[0,511,512,1023],measured_coalesced_reads=False)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True))
