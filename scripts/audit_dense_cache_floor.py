"""Post-hoc byte bounds at fixed representation and cache budgets, not a runtime benchmark."""
import argparse
import json
from pathlib import Path

from harpq.integrity import sha256_file
from harpq.memory_envelope import dense_cache_floor
from harpq.repaired_envelope import auth32_cases, auth32_name


def checked(path, digest):
    if sha256_file(path) != digest:
        raise ValueError(f'changed evidence: {path}')
    return json.loads(path.read_text())


def report(root, measured, digest):
    experiment = checked(measured, digest)
    names = [auth32_name(*case) for case in auth32_cases()]
    if set(experiment['rows']) != set(names):
        raise ValueError('need all twelve audited rows')
    groups = {}
    for name in names:
        row = experiment['rows'][name]
        scope = checked(root/name/'scope.json', row['scope'])
        native = checked(root/name/'native.json', row['native'])
        gpu, ram = (v << 20 for v in scope['cache_mib'])
        cold, *warm = native['steps']
        schedule = native['read_steps']
        if (cold['gpu_hits'] or cold['ram_hits'] or cold['weight_h2d'] != cold['ssd_logical']
                or len(native['steps']) != len(schedule) or any(s['prefix'] != 2 for s in schedule)):
            raise ValueError('requires a single fixed W4 payload and empty initial caches')
        for step, phase in zip(warm, schedule[1:], strict=True):
            if phase['phase'] != 'decode':
                continue
            if phase['columns'] != 1 or cold['requests'] != step['requests']:
                raise ValueError('requires a single-request full dense pass')
            key = (cold['ssd_logical'],gpu,ram,step['ssd_logical'],step['ssd_physical'],step['weight_h2d'])
            groups[key] = groups.get(key, 0) + 1
    fields = ('payload','gpu_cache','ram_cache','logical','aligned','h2d')
    return dict(measured=digest, cases=len(names), profiles=[
        dict(**dict(zip(fields,key,strict=True)), forwards=count, **dense_cache_floor(*key))
        for key,count in sorted(groups.items())])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('root','measured','out'):
        p.add_argument('--'+k, type=Path, required=True)
    p.add_argument('--sha256', required=True)
    a = p.parse_args()
    result = report(a.root,a.measured,a.sha256)
    with a.out.open('x') as f:
        json.dump(result,f,sort_keys=True,allow_nan=False)
