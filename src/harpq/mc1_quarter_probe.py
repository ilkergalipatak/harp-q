"""Post-hoc, observation-only explanation of the first quarter-panel set mismatch."""
import numpy as np
from .selector_witness import contrast,describe

PREFIX='1dfd9978eaf61769a98b657328417afd0b554ee5b7889cbd3707491ba139e5a8'
DENSE='g4-q064-dynamic-retain-oracle-play'
PHYSICAL='g2-q064-dynamic-retain-physical-play'


def site_report(dense,physical,dense_pages,physical_pages):
    report={k:describe(*v,p) for k,v,p in (('dense',dense,dense_pages),('physical',physical,physical_pages))}
    diff=report['input_contrast']=contrast(dense,physical)
    out,inc=diff['left_only'],diff['right_only']
    report['kind']='set' if out else 'identical' if np.array_equal(dense_pages,physical_pages) else 'order_only'
    if len(out)==len(inc)==1:
        a,b=out[0],inc[0]
        report['bands_dense_physical']=[a,b]
        report['dense_minus_physical_band_energy']={k:float(v[2][a]-v[2][b])
                for k,v in (('dense',dense),('physical',physical))}
    return report
