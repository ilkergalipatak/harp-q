"""Disjoint host buckets; nested W8 and CUDA stream measurements are not additive."""
def phases(wall,raw,*,certified=False):
    io,read,stage,copy,terminal,h2d,count,gpu=raw
    if (any(type(v) is not int or v<=0 for v in (wall,io,read,stage,copy,h2d,count,gpu))
            or type(terminal) is not int or (terminal!=0 if certified else terminal<=0) or count!=384 or
            read>io or terminal+copy>stage or io+stage+h2d>wall):
        raise ValueError("incomplete or overlapping expert phase accounting")
    return dict(file_read=read,file_metadata=io-read,validate=stage-copy,assemble=copy,
                h2d_call=h2d,other_host=wall-io-stage-h2d,wall=wall,
                terminal_parent=terminal,project_stream=gpu)


def rows(log,tag,width):
    found=[list(map(int,line.split()[1:])) for line in log if line.startswith(tag+' ')]
    if (len(found)!=320 or any(len(v)!=width+2 or v[:2]!=[j//32,j%32]
                              for j,v in enumerate(found))):
        raise ValueError('incomplete or reordered '+tag)
    return [v[2:] for v in found]
