"""Keep the offline text generator's checkpoint allowlist independent of its packet-verification mode."""
from .repaired_envelope import PACKAGE, DEMAND_TABLE


def opening_options(receipt, original, pin, extent, *, repaired=False):
    if receipt!=original and not (repaired and receipt==PACKAGE and pin==DEMAND_TABLE):
        raise ValueError('expected a verified offline model package')
    if pin is None:return {}
    if not extent or not isinstance(pin,str) or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):
        raise ValueError('demand opening requires --extent-reads and a trusted lowercase SHA-256')
    return dict(trusted_demand_sha256=pin)
