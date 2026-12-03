def requests(arm,k,j,selected,flat_slot):
    if not 0<=k<448 or not 0<=j<9 or arm not in ("split","flat"):
        raise ValueError("invalid physical request")
    high=3<=j<=6
    if arm=="flat":
        if 4<=j<=6 and flat_slot:return ()
        return (4,) if k==154 and not (high or selected) else (3,)
    even=(k//14)%2==0
    stages=[0]
    if even or high or selected:stages.append(1)
    if even and (high or selected) and not 4<=j<=6:stages.append(2)
    return tuple(stages)
