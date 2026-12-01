"""One immutable block, private to one Marian model and CUDA stream."""
from .marian_encoder_host import visit_pattern


def clock_schedule(i,n):
    if type(i)!=int or i not in range(8) or type(n)!=int or n<2:raise ValueError('invalid device clock')
    forward=[(320,False),(320,True),(336,True),(336,False)]
    cap,kept=(forward+forward[::-1])[i]
    return cap,kept,[0,1,*(range(n) if i<4 else reversed(range(n)))]


def lower_schedule(i):
    if type(i)!=int or i not in (0,1):raise ValueError('unexpected lower cap period')
    return 320,i==1


class DeviceBlock:
    def __init__(self):
        self.slot=None

    def resolve(self,i,scratch,fetch_host,allocate,upload):
        if i==1 and self.slot is not None:
            return self.slot,0,-2,0
        data,size,tag=fetch_host()
        dst=allocate() if i==1 else scratch
        copied=upload(dst,data)
        if i==1:self.slot=dst
        return dst,size,tag,copied


def mixed_trace(source,payload,frame):
    events=[];blocks=[]
    for i in range(6):
        on_gpu=source>0 and i==1
        on_host=i in (0,2,4)
        read=0 if source>0 and (on_gpu or on_host) else frame
        events.append([i,read,-2 if on_gpu else i//2 if on_host else -1])
        blocks.append([i,read,0 if on_gpu else payload])
    return events,blocks


def clock_witness(row,visit,kept,previous,payload,frame):
    if kept:
        events,blocks=mixed_trace(visit,payload,frame)
        addr,size=row['device_after_decode']
        if type(addr)!=int or addr<=0 or size!=payload or previous not in (None,addr):
            raise ValueError('device backing changed across timed translations')
    else:
        events=visit_pattern('bypass',visit,frame)
        blocks=[[i,f,payload] for i,f,_ in events];addr=None
        if 'device_after_decode' in row:raise ValueError('hidden GPU arena in control')
    if row['host']!=events or row['blocks']!=blocks:raise ValueError('different source or copy during clock')
    return addr,blocks


def summarize_rows(rows,parent,payload,frame,*,kept=True):
    """Use only completed sources; the caller separately verifies completion or OOM."""
    reads=uploads=guest=guest_decode=hits=0
    pointer=None
    decoder=[0,0]
    for j,(row,ref) in enumerate(zip(rows,parent,strict=True)):
        flow=row['flow']
        if any(row[k]!=ref[k] for k in ('id','sha','file_h2d')):
            raise ValueError('different panel, full scores or decoder traffic')
        if kept:
            events,blocks=mixed_trace(j,payload,frame)
            addr,size=flow['device_after_decode']
            if type(addr)!=int or addr<=0 or size!=payload or (pointer is not None and addr!=pointer):
                raise ValueError('changed device slot')
            pointer=addr
        else:
            events=visit_pattern('bypass',j,frame)
            blocks=[[i,f,payload] for i,f,_ in events]
            if 'device_after_decode' in flow:raise ValueError('undeclared persistent encoder')
        if (flow['host']!=events or flow['encode']!=blocks or flow['decode'] or flow['arena_after']!=0
                or flow['guest_encode']<sum(x[1] for x in blocks) or flow['guest_decode']<row['file_h2d'][0]):
            raise ValueError('incorrect source, retained backing, file bytes or device upload')
        reads+=sum(f>0 for _,f,_ in blocks);uploads+=sum(n>0 for _,_,n in blocks)
        hits+=sum(tag==-2 for _,_,tag in events)
        guest+=flow['guest_encode'];guest_decode+=flow['guest_decode']
        for k in range(2):decoder[k]+=row['file_h2d'][k]
    return dict(reads=reads,uploads=uploads,file=reads*frame,h2d=uploads*payload,gpu_hits=hits,
                guest_encode=guest,guest_decode=guest_decode,decoder_file_h2d=decoder)
