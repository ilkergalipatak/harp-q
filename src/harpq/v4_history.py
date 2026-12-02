"""Pinned, label-free V4 timing histories; never supply panel targets to a worker."""
from hashlib import sha256

HISTORIES={
    0:(22,'359cf95b9cea9fc7a1062d5a122177a1e7e8dcabf933498acaefa49bf8caaf8f'),
    16:(64,'e817ff9a5efa8a08e781d62c3e6399942852955e6c302d9bc32a877c923499fa'),
    48:(64,'0d56b6b0e833a419e7810d9b90ab7abc552f8b525023687acf43d60a3a609782'),
}


def slice_history(panel,row,rows,width,panel_pin,row_pin):
    if min(rows,width)<=0 or len(panel)!=rows*width*8 or not 0<=row<rows or sha256(panel).hexdigest()!=panel_pin:
        raise ValueError('wrong panel or row')
    out=panel[row*width*8:(row+1)*width*8]
    if sha256(out).hexdigest()!=row_pin:raise ValueError('wrong history')
    return out
