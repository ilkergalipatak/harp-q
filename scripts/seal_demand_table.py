"""Create a new versioned physical-packet table for an independently pinned complete v2 package."""
import argparse
import hashlib
from pathlib import Path
from harpq.chunk_container import ChunkedContainerReader


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path);p.add_argument('manifest_sha256');p.add_argument('out',type=Path)
    a=p.parse_args()
    with ChunkedContainerReader(a.weights) as r:table=r.build_demand_table(a.manifest_sha256)
    with a.out.open('xb') as f:f.write(table)
    print(hashlib.sha256(table).hexdigest(),len(table),flush=True)


if __name__=='__main__':main()
