"""Same development targets, conditioned on the preceding eight corpus tokens."""

PAST_PINS={"A":"bd1da4edd08773a6ea5b9873390feb838cc400ec0c5a9de4264a86da648a622e",
           "B":"8034580efc79852ae84ba37894ecde25124d4b3f59bbce168901e2ac17f72430"}
FIT_FOR={"A":"7ecb1934db365c305c48c0a59da13a1bc545cff27114e0cc5551a1b32e978dfa",
         "B":"7842c66d3ccf10c7b6cdab472a475eff512e3756c6b1be7d6136d68b08fc532d"}


def prefix_rows(source,starts,rows):
    if not starts or len(starts)!=len(rows):raise ValueError("incomplete starts")
    result=[]
    for offset,row in zip(starts,rows,strict=True):
        if (type(offset)!=int or offset<8 or len(row)!=65 or
                source[offset:offset+65]!=row):raise ValueError("invalid original window or prefix")
        result.append(source[offset-8:offset]+row)
    return result
