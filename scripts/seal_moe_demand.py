"""Offline: seal an immutable, private block package copy. Supply the printed index SHA to inference."""
import argparse
from pathlib import Path
from harpq.moe_demand import seal_groups

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('package',type=Path);p.add_argument('--receipt-sha',required=True)
    a=p.parse_args();print(seal_groups(a.package,a.receipt_sha))
