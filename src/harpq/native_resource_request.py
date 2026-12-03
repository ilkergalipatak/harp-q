"""Disjoint resource-only warmup selection; do not change historical timed placement."""


def placement(period,row,step_io,replication,admit_15):
    if admit_15:
        if (period,row,step_io,replication)!=(0,4,True,False):
            raise ValueError("15-layer resource probe requires unscored row 4")
        return 15
    if period not in (0,1) or row not in (range(40,48) if replication else range(4)):
        raise ValueError("unregistered native timing request")
    return 14
