"""Account for synchronous pack reads separately from direct io_uring inference traffic."""
from collections import Counter
import re


def audit_reads(lines,*,root,sizes,opens,tables,mode):
    if set(opens)!=set(sizes) or set(tables)!=set(sizes) or mode not in ('extent','demand'):
        raise ValueError('incomplete group ledger')
    expected=Counter();actual=Counter();indices=set()
    for group,count in opens.items():
        if not count:continue
        if mode=='demand':expected[group,'demand.sha256',0,tables[group]]=count
        else:
            for name,size in sizes[group].items():
                for pos in range(0,size,65536):
                    expected[group,name,pos,min(65536,size-pos)]=count
    root=str(root).rstrip('/')+'/'
    path=re.compile('<'+re.escape(root)+r'([^>]+)>')
    pread=re.compile(r'pread64\(\d+<[^>]+>, .*, (\d+), (\d+)\)\s+= (\d+)\s*$')
    for line in lines:
        m=path.search(line)
        if not m:continue
        group,_,name=m[1].rpartition('/')
        if name not in ('index.bin','demand.sha256') and not name.endswith('.pack'):continue
        if group not in opens or not opens[group]:raise ValueError('read from an inactive group')
        got=pread.search(line)
        if not got or got[1]!=got[3] or not int(got[1]):raise ValueError('unexpected synchronous model access')
        if name=='index.bin':indices.add(group);continue
        actual[group,name,int(got[2]),int(got[1])]+=1
    if indices!={g for g,n in opens.items() if n} or actual!=expected:
        raise ValueError('incomplete trace or incorrect pack/table extent multiplicity')
    def total(is_table):
        return sum(n*size for (_,name,_,size),n in actual.items() if (name=='demand.sha256')==is_table)
    return dict(pack_bytes=total(False),table_bytes=total(True),opens=opens,
                pack_preads=sum(n for (_,name,_,_),n in actual.items() if name.endswith('.pack')))
