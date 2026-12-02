"""Experimental residency policy for a matched B1 CPU/GPU gate comparison."""
from .b1_reader import placement

BODY = 32116224
OPERANDS = 4*(4096+14336)
HOST_LIB = 'c56f6ade752bec7cdcd3a458111bea45ed12fa78370896d76980bb14f4d8495f'


def gate_slots(costs, gpu, ram, gib):
    if type(gib) != int or gib not in (2,4):
        raise ValueError('unregistered guest cap')
    names = [f'model.layers.{j}.mlp.gate_proj' for j in range(11 if gib==2 else 32)]
    used = len(names)*BODY
    if used+OPERANDS>ram or any(n not in costs or costs[n][1]!=BODY for n in names):
        raise ValueError('unfunded gate placement or wrong prefix size')
    slots = placement({n:c for n,c in costs.items() if n not in names}, gpu, ram-used-OPERANDS)
    slots = {n:(tier,off+(used if tier=='ram' else 0),count) for n,(tier,off,count) in slots.items()}
    slots.update({n:('ram',j*BODY,BODY) for j,n in enumerate(names)})
    return slots,names
