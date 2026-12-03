"""A fixed two-endpoint table: what is contiguous on disk and when it is read."""
def recipe(k,always_high):
    if not 0<=k<448:raise ValueError("invalid group")
    if always_high:return (3,),()
    return ((0,),(1,)) if k//14%2 else ((0,1),(2,))


def accesses(always_high,j,slot):
    if not 0<=j<=8:raise ValueError("invalid forward")
    if 4<=j<=6 and slot:return ()
    return (0,1) if not always_high and 3<=j<=6 else (0,)
