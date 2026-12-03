"""Accounting for substituting four verified on-demand Q4_K down extents."""
LAYERS=(4,14,16,26)
WIRE=33030144
PAID=31338496


def check_scratch(receipt,mode):
    """Virtual capacity, not page residency: renew keeps the 107,520,000 B mapping."""
    if (mode not in ('stock','joint','matched') or receipt['host_scratch']!=107520000
        or receipt['device_scratch']!=234881024 or receipt['aligned_staging']!=(0 if mode=='stock' else 512<<10)):
        raise ValueError('unexpected host/device scratch geometry')


def bill(tiers,j,framed):
    if len(tiers)!=4 or any(t not in ('gpu','host','transient') for t in tiers) or type(j)!=int or not 0<=j<9:
        raise ValueError('invalid four-target accounting input')
    g,h,c=(tiers.count(t) if framed else 0 for t in ('gpu','host','transient'))
    n=g+h+c
    def net(b,k,v):return [b-v*WIRE,k-v]
    return dict(common=net(597491712,44,c) if j else net(2071461888,160,n),
                h2d=net(997982208,73,h+c) if j else net(2071461888,160,n),
                ram=net(400490496,29,h),gpu=net(1073479680,87,g),
                target_read=n*PAID,target_h2d=n*WIRE)


def matched(tiers,j):
    """Only physical cache misses reach the storage reader; host hits still cross PCIe."""
    native=bill(tiers,j,False)
    reads=[i for i,t in zip(LAYERS,tiers,strict=True) if not j or t=='transient']
    copies=[i for i,t in zip(LAYERS,tiers,strict=True) if not j or t!='gpu']
    b,n=native['common']
    return dict(native,reads=reads,copies=copies,common=[b-WIRE*len(reads),n-len(reads)],
                target_read=PAID*len(reads),target_h2d=WIRE*len(copies))
