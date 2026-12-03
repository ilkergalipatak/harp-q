"""Small, path-redacted diagnostics for the first RAM admission boundary."""
import re


def parent_slots(bank,phase):
    if not hasattr(bank,'slots'):
        if phase=='model-setup':return None
        raise ValueError('parent pipeline missing after construction')
    slots=[buf for pair in bank.slots for buf in pair]
    if len(slots)!=4 or len({id(x) for x in slots})!=4:raise ValueError('wrong parent owners')
    return slots


def group_rss(lines):
    """Count each mapping's Rss once; don't add PSS, clean pages or shmem again."""
    groups = {}
    header = re.compile(r'^[0-9a-fA-F]+-[0-9a-fA-F]+\s')
    key = None
    seen = False
    for line in lines:
        if header.match(line):
            if key is not None and not seen:
                raise ValueError('no RSS for previous mapping')
            fields = line.rstrip().split(None,5)
            if len(fields)<5: raise ValueError('bad mapping header')
            path = fields[5].lower() if len(fields)==6 else ''
            if path.startswith(('/dev/zero','/memfd:','/dev/shm/')): key='shared-anon'
            elif not path or path[0]=='[': key='anon'
            elif '/torch/' in path or 'libtorch' in path: key='torch'
            elif '/triton/' in path or 'libllvm' in path: key='compiler'
            elif '/nvidia/' in path or 'libcuda' in path or '/dev/dxg' in path: key='cuda'
            elif path.endswith(('.pack','.safetensors','.gguf')): key='weights'
            else: key='other'
            seen=False
        elif line.startswith('Rss:'):
            fields=line.split()
            if key is None or seen or len(fields)!=3 or fields[2]!='kB' or not fields[1].isdecimal():
                raise ValueError('invalid mapping RSS')
            groups[key] = groups.get(key,0)+1024*int(fields[1])
            seen=True
    if not seen: raise ValueError('incomplete smaps')
    return groups


def delta(a,b):
    out = {k:b[k]-a[k] for k in ('current','anon','file','kernel')}
    out['unassigned'] = out['current']-sum(out[k] for k in ('anon','file','kernel'))
    return out
