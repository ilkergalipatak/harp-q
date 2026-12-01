"""Descriptive external-to-this-run check; no retuning, targets or timing comparisons."""
import argparse
import json
from pathlib import Path

from audit_marian_bands import read, require
from harpq.marian_full_stream import WMT_VIEW, blind_sources
from harpq.marian_history import compare_rows

OLD='0fe4c80ffb9eff035af0dab37272c14c75c06567065d1d72cca89f92c9dd9126'


def compare(study,old,verified):
    result=read(study/'verified.json',verified)
    view=read(study/'free.json',WMT_VIEW)['rows'];blind_sources(view)
    require(result['view']==WMT_VIEW and result['sentences']==256,'wrong new study')
    archive=read(old/'manifest.json',OLD);parts=archive['parts']
    require(len(parts)==16 and archive['view']==WMT_VIEW,'wrong historical panel')
    prior=[]
    for i,pin in enumerate(parts,1):
        rows=read(old/f'part-{16*i:03}.json',pin);require(len(rows)==16,'partial historical batch')
        prior.extend(rows)
    arms={}
    for arm,a in result['arms'].items():
        now=read(study/(arm+'.json'),a['pin'])
        arms[arm]=compare_rows(view,prior,now['rows'])
    return dict(current=verified,old=OLD,sentences=len(prior),matching_sentences=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study',type=Path);p.add_argument('old',type=Path);p.add_argument('verified')
    print(json.dumps(compare(**vars(p.parse_args())),sort_keys=True))
