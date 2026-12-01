"""Traffic feasibility on archived WMT histories; never a two-request GPU clock."""
import argparse,json
from pathlib import Path
from audit_marian_clock import ARMS,CACHE_LEDGER,CACHE_RESULT,DOCS,ledger,parts,read,require
from audit_marian_policy_clock import EVIDENCE
from harpq.integrity import sha256_file
from harpq.marian_band_cache import CAPS,CODE,FILE,FRAME_PAIR,GPU,receipt,sources
from harpq.marian_two_ready import replay_pair

def screen(wmt):
    root=wmt/"cache-v1";pins=ledger(EVIDENCE/"marian-cache.sha256")
    require(sha256_file(root/"receipts.sha256")==CACHE_LEDGER,"wrong qualification ledger")
    qualified=read(root/"result.json",CACHE_RESULT)["cells"]
    docs=read(wmt/"free-v1/score-v1/witness.json",DOCS)["docs"]
    require(len(docs)==256 and len(set(docs))==170,"wrong WMT population")
    cells={};panel_ids=None
    for cap in ("narrow","wide"):
        for arm in ARMS:
            key=f"{cap}/{arm}";d=root/key;m=read(d/"manifest.json",pins[f"{key}/manifest.json"])
            data=list(parts(d,m));seq=[];ids=[r["id"] for r in data]
            require(len(set(ids))==len(ids)==256 and (panel_ids is None or ids==panel_ids),"different panel order")
            panel_ids=ids;observed=[0,0]
            for r in data:
                bands=bytes.fromhex(r["bands"]);tiers=sources(bands,*CAPS[cap])
                require(len(bands)==6*len(r["ids"]) and tiers.hex()==r["sources"],"wrong original route or tier")
                ranges=((s,b*FRAME_PAIR if s==FILE else -1,FRAME_PAIR if s==FILE else 0,CODE if s!=GPU else 0)
                        for b,s in zip(bands,tiers,strict=True))
                got=receipt(bands,ranges)
                require(all(v==r[k] for k,v in got.items()),"wrong original physical receipt")
                for i,n in enumerate(r["file_h2d"]):observed[i]+=n
                seq.append(bands)
            pairs=[(replay_pair(x,y,cap),replay_pair(y,x,cap)) for x,y in zip(seq[::2],seq[1::2],strict=True)]
            orders=[]
            for k in (0,1):
                cell={a:[sum(p[k][a][i] for p in pairs) for i in (0,1)] for a in ("serial","paired")}
                cell["fraction_saved"]=[1-v/u for u,v in zip(cell["serial"],cell["paired"],strict=True)]
                orders.append(cell)
            require(observed==[qualified[key][v] for v in ("file","h2d")],"source bills differ from qualification")
            cells[key]=dict(orders=orders,coactive=sum(p[0]["coactive"] for p in pairs),
               shared=sum(p[0]["shared"] for p in pairs),solo=sum(p[0]["solo"] for p in pairs),
               pairs_save_both_in_both_orders=sum(all(all(x<y for x,y in zip(r["paired"],r["serial"],strict=True))
                                                      for r in p) for p in pairs),original_file_h2d=observed,
               passes=all(min(c["fraction_saved"])>=.1 for c in orders))
    return dict(cache_qualification=CACHE_RESULT,pairs=128,sentences=256,documents=170,
                same_document_pairs=sum(x==y for x,y in zip(docs[::2],docs[1::2],strict=True)),
                cells=cells,admit_physical=all(c["passes"] for c in cells.values()),measured_two_request_speed=False)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("wmt",type=Path)
    print(json.dumps(screen(p.parse_args().wmt),sort_keys=True))
