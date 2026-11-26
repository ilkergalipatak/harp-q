"""Read actual GPU kernels inside synchronized NVTX bursts; never turn host time into kernel time."""
import math


def require(ok,message):
    if not ok:raise ValueError(message)


def interval(db,lo,hi,arm,ops,*,wide_rows=None,lane_table=False):
    require(hi>lo and arm in (0,1,2) and ops>0,'invalid capture interval')
    require(not lane_table or wide_rows is not None,'table experiment requires the wide grid')
    for table in ('CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMCPY2','CUPTI_ACTIVITY_KIND_MEMSET'):
        if db.execute('select 1 from sqlite_master where name=?',(table,)).fetchone():
            require(not db.execute(f'select 1 from {table} where start<? and end>? limit 1',
                                   (hi,lo)).fetchone(),'device transfer in timed interval')
    wide=wide_rows is not None and arm==0
    if wide:require(wide_rows in (4096,14336),'unsupported W4 grid')
    grid=',k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ' if wide else ''
    symbol='shortName' if wide else 'demangledName'
    records=db.execute(f'''select k.start,k.end,s.value,k.deviceId{grid} from CUPTI_ACTIVITY_KIND_KERNEL k
                          join StringIds s on k.{symbol}=s.id where k.start<? and k.end>?
                          order by k.start''',(hi,lo))
    mul=[];activation=[];prev=lo
    for a,b,name,device,*geometry in records:
        require(device==0 and prev<=a<b<=hi,'wrong device, overlap or partial kernel')
        if wide:
            expected='TableResidentW4Kernel' if lane_table else 'WideResidentW4Kernel'
            require(name==expected and geometry==[wide_rows//4,1,1,256,1,1],
                    'missing or incorrect resident W4 dispatch')
            mul.append(b-a)
        elif ('mul_mat_vec_q' if arm else 'ProgressiveGemvKernel') in name:mul.append(b-a)
        elif arm and 'quantize_q8_1' in name:activation.append(b-a)
        else:raise ValueError('unexpected CUDA kernel: '+name)
        prev=b
    require(len(mul)==ops and len(activation)==(ops if arm else 0),'wrong number of actual kernels')
    return dict(multiply=sum(mul),total=sum(mul)+sum(activation))


def verdict(ratios,clocks):
    require(len(ratios)==len(clocks)==6 and all(math.isfinite(x) and x>0 for x in ratios),'missing valid pair')
    return 'inconclusive-clocks' if not all(clocks) else 'pass' if min(ratios)>=.85 else 'below'
