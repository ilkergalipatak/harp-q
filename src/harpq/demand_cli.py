"""Keep the offline text generator's checkpoint allowlist independent of its packet-verification mode."""
from .repaired_envelope import PACKAGE, DEMAND_TABLE


def opening_options(receipt, original, pin, extent, *, repaired=False):
    if receipt!=original and not (repaired and receipt==PACKAGE and pin==DEMAND_TABLE):
        raise ValueError('expected a verified offline model package')
    if pin is None:return {}
    if not extent or not isinstance(pin,str) or len(pin)!=64 or any(c not in '0123456789abcdef' for c in pin):
        raise ValueError('demand opening requires --extent-reads and a trusted lowercase SHA-256')
    return dict(trusted_demand_sha256=pin)


def repaired_opening_options(receipt,pin,extent):
    """Explicit repaired Mistral: the receipt pins the family even without a demand table."""
    if pin is not None and pin!=DEMAND_TABLE:raise ValueError('wrong repaired Mistral packet table')
    return opening_options(receipt,PACKAGE,pin,extent)


def verify_history_profile(*,model,prefix,cohort,limit,eligible,caches,compact,extent,pin):
    if model!='mistral-repaired' or cohort or prefix!=2:
        raise ValueError('history verification requires single-stream repaired Mistral')
    if limit is None and eligible is None:return  # Existing fixed W4 path.
    if (limit!=4<<30 or sorted(eligible or [])!=[2,3] or
            caches not in ((256<<20,256<<20),(256<<20,1280<<20)) or
            not compact or not extent or pin!=DEMAND_TABLE):
        raise ValueError('adaptive verification requires the measured 4 GiB read limit, prefixes 2 and 3, '
                         '256/256 or 256/1280 MiB caches, compact RAM and trusted demand extent reads')
