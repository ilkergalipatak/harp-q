"""Byte accounting for three existing SHA operations in Granite's trained packet reader."""
import numpy as np
from .granite_rtn_wire import frame_size,length


def byte_work(rows):
    a=np.asarray(rows)
    if a.ndim!=2 or a.shape[1]!=8 or a.dtype.kind not in 'iu' or not len(a):
        raise ValueError("expected native projection receipts")
    part,want,got,file,prior=a[:,2],a[:,3],a[:,4],a[:,5],a[:,7]
    if (not np.isin(part,[0,1]).all() or not np.isin(got,[3,4]).all()
            or not np.array_equal(want,got) or not np.isin(prior,[0,1,2]).all()):
        raise ValueError("expected complete two-projection W6/W8 traces")
    charged=np.zeros(len(a),dtype=np.int64);body=terminal=calls=0
    for p,cols in enumerate((1024,512)):
        for s in range(4):
            fetched=(part==p)&(got>s)&((prior==0)|(s==3))
            count=int(fetched.sum());extent=8*frame_size(cols,s)
            charged[fetched]+=extent;body+=count*8*length(cols,s)
            if s==3:terminal+=count*extent;calls+=count*8
    if not np.array_equal(charged,file):raise ValueError("observed file bill differs from selected stages")
    total=int(charged.sum())
    return dict(file_bytes=total,all_stage_sha_bytes=2*total+body,
                terminal_sha_bytes=terminal,terminal_calls=calls)
