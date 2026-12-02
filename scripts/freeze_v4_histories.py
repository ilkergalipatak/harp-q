"""Export only the two sealed input histories, outside the inference sandbox."""
import argparse
from pathlib import Path
from harpq.split_purchase import INPUT_C
from harpq.v4_history import HISTORIES,slice_history


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('panel',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args();data=a.panel.read_bytes()
    for i in (16,48):
        width,pin=HISTORIES[i];raw=slice_history(data,i,64,width,INPUT_C,pin)
        with (a.out/f'reuse-row{i}.i64').open('xb') as f:f.write(raw)
