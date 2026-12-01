"""Portable replay of the full Marian translation gate; no Torch or model required."""
from .marian_band_cache import CAPS, CODE, FILE, FRAME_PAIR, RAM, receipt, sources
from .marian_encoder_stream import decision as full_decision, layout, shapes
from .marian_generate import validate_row

ME1 = '4fefd4e7115561cbb4cd0bc532913516ccf38f24b87468663c61c32b71bd26f0'
META = '3e0bdd57e32e73b39ea61167d4698396c5b09cd785b5e76b0d4aba6046233332'
WMT_VIEW = 'f7cd7ed508850d7ea032d4f46142778ff8733bcdb0fcb55d591b8e9097dfa606'
UNPACK = 'dd0d968a4c367412fbbef81014495e8f70e65797c37a8de798167e657e4271aa'
TIES = ('model.shared.weight','model.encoder.embed_tokens.weight',
        'model.decoder.embed_tokens.weight','lm_head.weight')


def blind_sources(rows):
    if (len(rows)!=256 or any(set(r)!={'id','src'} or not isinstance(r['src'],list)
            or not 1<=len(r['src'])<=512 or r['src'][-1]!=0 or
            any(type(t)!=int or not 0<=t<58101 for t in r['src']) for r in rows)
            or len({r['id'] for r in rows})!=256):
        raise ValueError('expected all 256 identified source-only WMT segments')
    return [r['src'] for r in rows]


def inspect_case(row, flow, src, stream, *, ram_hits=(), gpu_hits=()):
    validate_row({'id':0,'src':src},dict(row,id=0),'dynamic')
    if (row['src']!=src or row['kv_steps']!=len(row['ids']) or len(row['scores'])!=len(row['ids'])
            or any(len(bytes.fromhex(h))!=32 for h in [row['hidden'],*row['scores']])):
        raise ValueError('incomplete source, score or KV witnesses')
    bands=bytes.fromhex(row['bands'])
    events=sources(bands,*CAPS['wide'])
    expected=receipt(bands,((s,b*FRAME_PAIR if s==FILE else -1,FRAME_PAIR if s==FILE else 0,
                             CODE if s in (FILE,RAM) else 0) for b,s in zip(bands,events,strict=True)))
    if any(row[k]!=v for k,v in expected.items()):
        raise ValueError('selected band reads or uploads differ from independent replay')
    _,n,b=layout(shapes())
    if ram_hits and (not stream or not set(ram_hits)<=set(range(6)) or len(set(ram_hits))!=len(ram_hits)):
        raise ValueError('invalid RAM hit list')
    if gpu_hits and (not stream or tuple(gpu_hits)!=(1,) or 1 in ram_hits):
        raise ValueError('invalid retained device hit')
    blocks=[[i,0 if i in ram_hits or i in gpu_hits else b,0 if i in gpu_hits else n]
            for i in range(6)] if stream else []
    if (flow['encode']!=blocks or flow['decode'] or flow['arena_after']!=0
            or flow['guest_encode']<sum(t[1] for t in blocks) or flow['guest_decode']<expected['file_h2d'][0]):
        raise ValueError('unexpected encoder residency or incomplete I/O')
