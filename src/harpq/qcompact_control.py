"""Complete teacher-forced event validation for the supplemental llama.cpp clock."""


def parse_steps(text,ids):
    rows=text.splitlines()
    if len(ids)!=2 or any(len(seq)!=12 for seq in ids) or len(rows)!=24:
        raise ValueError("expected two complete panels")
    result=[[],[]]
    for j,line in enumerate(rows):
        lane,pos,fed,chosen,ns=map(int,line.split())
        if ((lane,pos)!=divmod(j,12) or fed!=ids[lane][pos] or
                not 0<=fed<32000 or not 0<=chosen<32000 or ns<=0):
            raise ValueError("wrong context or clock")
        result[lane].append(dict(input=fed,next=chosen,ns=ns))
    return result
