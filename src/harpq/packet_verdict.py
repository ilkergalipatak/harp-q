"""Decision layer: identical selected extents cannot win through reduction order."""
from math import isclose, isfinite


def paired_result(pairs, prefix, frozen, static):
    if not pairs or not all(isfinite(v) and v>=0 for v in (frozen,static)):
        raise ValueError('invalid paired loss')
    if all(tuple(p)==(prefix,prefix) for p in pairs):
        if not isclose(frozen,static,rel_tol=1e-12,abs_tol=1e-14):
            raise ValueError('identical maps did not reconstruct the same output')
        return 'same-map'
    if isclose(frozen,static,rel_tol=1e-12,abs_tol=1e-14):
        return 'tie'
    return 'win' if frozen<static else 'loss'
