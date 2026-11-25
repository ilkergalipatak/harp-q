"""User-selected weight retention, separate from the process's total memory envelope."""


def cache_limits(preset, pair):
    if pair is None:
        if preset not in (None,'split','zero'):raise ValueError('unknown cache preset')
        n=0 if preset=='zero' else 256<<20
        return preset or 'split',n,n
    if (preset is not None or len(pair)!=2 or
            any(type(n) is not int or not 0<=n<=4096 for n in pair)):
        raise ValueError('specify a preset or two integer cache capacities (0..4096 MiB)')
    return 'custom',pair[0]<<20,pair[1]<<20
