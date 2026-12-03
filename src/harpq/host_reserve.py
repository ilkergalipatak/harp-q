"""Shadow decisions at one actual sample (not a simulated allocation trajectory)."""


def bounds(charge,size,limit,common,resident,parent_guard):
    args=(charge,size,limit,common,resident,parent_guard)
    if (any(type(x)!=int for x in args) or charge<0 or size<=0 or limit<=0 or common<=0
            or not 0<=resident<=common or parent_guard<=0):
        raise ValueError('invalid physical observation')
    full=charge+size+common+parent_guard
    return full<=limit,full-resident<=limit
