"""Summarize causal-prefix checkpoints from one monotonic clock on one host."""
from collections import Counter
import re


def checkpoint_table(launch, ready, steps, *, width, lengths=(16, 32, 64, 128)):
    if (not lengths or list(lengths) != sorted(set(lengths)) or width < 1 or
            any(n <= 0 or n % width for n in lengths) or not 0 < launch < ready or
            len(steps) * width != lengths[-1]):
        raise ValueError('incomplete or incompatible prefix sweep')
    total = Counter()
    last = ready
    table = []
    for i, step in enumerate(steps, 1):
        end, counts = step['end_ns'], step['counts']
        if (step['rows'] != width or end <= last or
                any(type(counts.get(k)) is not int or counts[k] <= 0
                    for k in ('ssd_physical','weight_h2d'))):
            raise ValueError('invalid CUDA observation')
        last = end
        total.update(counts)
        if i * width in lengths:
            if type(step['token']) is not int or not 0 <= step['token'] < 32000:
                raise ValueError('missing first greedy token')
            table.append(dict(length=i*width, token=step['token'], setup_ns=ready-launch,
                              prefill_ns=end-ready, launch_to_token_ns=end-launch,
                              ssd_physical=total['ssd_physical'], weight_h2d=total['weight_h2d']))
    return table


def conventional_row(prefix,layers,stdout,stderr):
    events=[list(map(int,line.split())) for line in stdout.splitlines()]
    if (len(events)!=4 or any(len(e)!=5 for e in events) or len(prefix) not in (16,32,64,128)
            or any(type(i) is not int or not 0<=i<32000 for i in prefix)):
        raise ValueError('incomplete source or token events')
    launch,ready=events[0][2:4];last=ready
    for i,(step,token,origin,rdy,end) in enumerate(events):
        if (step!=i or not 0<=token<32000 or origin!=launch or rdy!=ready or
                not 0<launch<ready or not last<end):raise ValueError('invalid timing event')
        last=end
    if layers not in (2,33) or f'offloaded {layers}/33 layers to GPU' not in stderr:
        raise ValueError('missing CUDA placement evidence')
    buffers={k:float(v) for k,v in re.findall(r'(\S+) model buffer size\s*=\s*([\d.]+) MiB',stderr)}
    if not buffers.get('CUDA0') or not buffers.get('CPU_Mapped'):
        raise ValueError('missing model buffer sizes')
    return dict(length=len(prefix),gpu_layers=layers,ids=prefix,tokens=[e[1] for e in events],
                model_buffers_mib=buffers,setup_ns=ready-launch,prefill_ns=events[0][-1]-ready,
                launch_to_token_ns=events[0][-1]-launch,
                decode_ns=[b[-1]-a[-1] for a,b in zip(events,events[1:])])
