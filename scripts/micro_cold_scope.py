"""Check what the child can read, then evict and inspect its private guest pages."""
import os
from pathlib import Path
from harpq.micro_cold import PAYLOAD, candidate_files, load_sealed, visible_files, verify_views


def qualify(fixture,seal,argv):
    from anchor_cold_files import cold_inventory
    from .anchor_private import check_cold_pages
    fixture=Path(fixture);model=fixture/'model';files=candidate_files(fixture)
    meta=load_sealed(fixture/'seal.json',seal)
    if argv[2]!='scripts/qcompact_device.py':raise ValueError('wrong worker')
    views=visible_files(files,*map(Path,argv[3:7]),Path(argv[11]),Path(argv[argv.index('--row-index')+1]))
    if any(not os.statvfs(p).f_flag & os.ST_RDONLY for paths in views.values() for p in paths):
        raise ValueError('writable worker view')
    aliases=verify_views(model,views)
    data=cold_inventory(model,files,meta,'eight-page',seal)
    check_cold_pages(files,meta,data)
    if aliases!=verify_views(model,views):raise ValueError('worker view changed')
    return dict(**data,aliases=aliases,payload=PAYLOAD)
