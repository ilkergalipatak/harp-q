"""Frozen resource and numerical contract for one real v2 Mistral projection."""
NAME='model.layers.16.mlp.down_proj'
PREP='5a6952eb85ab7af05aa5567eada3604d9b9697af3d79c0cbce984ffc1097fca3'
DEMAND='de5f4145503a75553e99d053c13c835a432062174298d6242477cc59292642dd'
SCHEDULE=(1,2,3,4,3,2,1,2,4)


def verify_io(r,p):
    if type(p)!=int or not 1<=p<=4:raise ValueError('invalid prefix')
    expected=dict(effective=p,stop=0,requests=p*64,chunks=p*64,discarded=0,gpu_hits=0,ram_hits=0,
                  ssd_physical=p*15728640,activation_h2d=0,activation_d2h=0)
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError(f'wrong prefix I/O: {r}')
