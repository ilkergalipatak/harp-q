"""Bounded expert rows and an independent top-2 call oracle for the controlled pilot."""
_FFN = {'w1':'gate_proj', 'w2':'down_proj', 'w3':'up_proj'}


def expert_spans(rows):
    if type(rows) is not int or rows < 0:
        raise ValueError('invalid expert row count')
    return tuple((lo,min(rows,lo+8)) for lo in range(0,rows,8))


def fixture_matrix(expert, component):
    """Fixture only: eight trained Mistral FFNs, not pretrained Mixtral experts."""
    if type(expert) is not int or not 0 <= expert < 8 or component not in _FFN:
        raise ValueError('unknown fixture expert or component')
    return f'model.layers.{expert}.mlp.{_FFN[component]}'


def expected_calls(routes):
    if not routes or any(len(pair)!=2 or pair[0]==pair[1] or
            any(type(e) is not int or not 0<=e<8 for e in pair) for pair in routes):
        raise ValueError('expected distinct top-2 expert IDs per token')
    counts = [sum(e in pair for pair in routes) for e in range(8)]
    return [(e,w,hi-lo) for e,n in enumerate(counts) for w in ('w1','w3','w2')
            for lo,hi in expert_spans(n)]


def split_read_evidence(packet, per_call, total, *, first=False):
    if (len(packet)!=len(per_call) or not packet or
            any(type(n) is not int or n<0 for n in [*packet,*per_call,total]) or
            any(n<p for n,p in zip(per_call,packet,strict=True)) or total<sum(per_call)):
        raise ValueError('invalid or undercounted process block read evidence')
    if not first and (list(per_call)!=list(packet) or total!=sum(packet)):
        raise ValueError('post-first-use block reads do not match every requested projection')
    return dict(packet_bytes=sum(packet),process_bytes=total,per_call_process_bytes=list(per_call),
                outside_projection_bytes=total-sum(per_call))
