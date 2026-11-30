"""Design-time traffic for restoring one Granite expert matrix type to BF16."""
from .anchor_packets import length,frame_size

ARMS=("bf16","w6","input_bf16","output_bf16")


def budgets(arm):
    if arm not in ARMS:raise ValueError("unknown expert precision combination")
    file=h2d=0
    for part,cols in (("input",1024),("output",512)):
        if arm in ("bf16",part+"_bf16"):
            file+=1024*cols*2
            h2d+=1024*cols*2
        else:
            file+=8*sum(frame_size(cols,s) for s in range(3))
            h2d+=8*sum(length(cols,s) for s in range(3))
    return file*24*8,h2d*24*8
