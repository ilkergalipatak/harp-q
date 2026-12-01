"""Second-panel selection is blind to model outputs and language scores."""
from collections import defaultdict
from hashlib import sha256
from .marian_full_stream import blind_sources
from .marian_band_cache import CAPS, CODE, FILE, FRAME_PAIR, RAM, receipt, sources

PANEL='f9559f267b8db557977a57c1f2128a5ec3814dc04337548b669ab274981bb569'
FREE='1d46049d01efe366e475b8a85351113c79f11945c850ac4046c8558f337995f7'
TEACHER='dee4693a0020f6f2bf273bae3f99c6010689e30cbd0f2e97378af0d71caa3daa'


def bill(row,folded):
    steps=len(row['ids'])
    if not steps:raise ValueError('empty history')
    if folded:
        if row['resident_calls']!=[steps]*6 or {'bands','file_h2d','ranges_sha','sources'} & row.keys():
            raise ValueError('incorrect resident matrix calls')
        return [0,0]
    bands=bytes.fromhex(row['bands']);events=sources(bands,*CAPS['wide'])
    expected=receipt(bands,((s,b*FRAME_PAIR if s==FILE else -1,FRAME_PAIR if s==FILE else 0,
                             CODE if s in (FILE,RAM) else 0) for b,s in zip(bands,events,strict=True)))
    if len(bands)!=steps*6 or any(row[k]!=v for k,v in expected.items()):
        raise ValueError('decoder extent, source, or transfer mismatch')
    return expected['file_h2d']


def arm(i,clock,n):
    """Folded decoder, teacher forcing, retained device block, visit order."""
    if type(n)!=int or n<2 or type(i)!=int or i not in range(8 if clock else 4):
        raise ValueError('unregistered panel period')
    if not clock:return i in (0,3),i>=2,True,list(range(n))
    f=[(True,False),(True,True),(False,True),(False,False)]
    folded,kept=(f+f[::-1])[i]
    return folded,False,kept,[0,1,*(reversed(range(n)) if i>=4 else range(n))]


def checked_view(view,teacher):
    rows=view['rows'];keys={'id','src','tgt'} if teacher else {'id','src'}
    if set(view)!={'panel','rows'} or view['panel']!=PANEL or any(set(r)!=keys for r in rows):
        raise ValueError('view exposes undeclared fields or different panel')
    blind_sources([{k:r[k] for k in ('id','src')} for r in rows])
    if teacher:blind_sources([dict(id=r['id'],src=r['tgt']) for r in rows])
    return rows


def unseen(eligible,old,authored,take=256,min_docs=32):
    ids={r['id'] for r in old};forbidden=[*old,*authored]
    sources={tuple(r['src']) for r in forbidden};targets={tuple(r['tgt']) for r in forbidden}
    groups=defaultdict(list)
    for r in eligible:
        if r['id'] not in ids and tuple(r['src']) not in sources and tuple(r['tgt']) not in targets:
            groups[r['doc']].append(r)
    def order(prefix,value):return sha256((prefix+value).encode()).digest(),value
    docs=sorted(groups,key=lambda d:order('harpq-wmt-rep-doc-v1:',d))
    for d in docs:groups[d].sort(key=lambda r:order('harpq-wmt-rep-seg-v1:',r['id']),reverse=True)
    selected=[]
    while len(selected)<take and any(groups.values()):
        for d in docs:
            while groups[d]:
                r=groups[d].pop();src,tgt=tuple(r['src']),tuple(r['tgt'])
                if r['id'] in ids or src in sources or tgt in targets:continue
                selected.append(r);ids.add(r['id']);sources.add(src);targets.add(tgt);break
            if len(selected)==take:break
    if len(selected)!=take or len({r['doc'] for r in selected})<min_docs:
        raise ValueError('insufficient disjoint segments or documents')
    return selected
