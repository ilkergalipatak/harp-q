"""Nanosecond accounting: the CUDA event clock is concurrent, not additive."""
PHASES=("fence","setup","read","gather","auth","submit","dma_event")

def account(rows,wall):
    if type(wall)!=int or wall<=0 or len(rows)!=32:raise ValueError("incomplete scan clock")
    totals=dict.fromkeys(PHASES,0)
    for i,row in enumerate(rows):
        if len(row)!=len(PHASES)+1 or row[0]!=i or any(type(v)!=int or v<0 for v in row):
            raise ValueError("invalid layer spans")
        for k,v in zip(PHASES,row[1:],strict=True):totals[k]+=v
    rest=wall-sum(totals[k] for k in PHASES[:-1])
    if rest<0:raise ValueError("overlapping CPU spans")
    return dict(**totals,other_wall=rest)
