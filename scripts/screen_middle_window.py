"""No model, rerouting or GPU use: how much middle work fits after the verified base?"""
import json
from pathlib import Path
import statistics
from harpq.integrity import sha256_file as H
from middle_window import bound


def screen(root):
    witness=root/'witness.json';p=root/'w.ahead/temporal.jsonl';v=json.loads(witness.read_bytes())
    assert H(p)==v['arms']['ahead']['pins']['temporal']
    with p.open() as f:t=[json.loads(l) for l in f]
    assert len(t)==27
    measured=[bound(events,448) for i,events in enumerate(t[9:]) if i%9]
    assert len(measured)==16
    cols=list(zip(*measured,strict=True))
    return {'witness':H(witness),'groups':16*448,'fully_fitting':sum(cols[3]),
            'mean_ms':dict(zip(('middle','release_to_demand','maximum_cover'),
                               (statistics.mean(c)/1e6 for c in cols[:3]),strict=True))}


if __name__=='__main__':
    if not __debug__:raise RuntimeError('evidence checks require assertions')
    print(json.dumps(screen(Path.cwd()),sort_keys=True,allow_nan=False))
