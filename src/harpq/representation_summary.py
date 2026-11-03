"""Independent C2 evidence arithmetic and frozen decision; no metric fitting/import."""
import math
import re

from .representation_diagnostic import CONDITIONS
from .representation_protocol import matrix_names

REFERENCES = ('rtn4','grid_rtn4','gptq4')
THRESHOLDS = {1:.90,2:.95}


def _finite(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def _same(actual, expected):
    if expected is None:
        return actual is None
    return _finite(actual) and math.isclose(actual,expected,rel_tol=1e-12,abs_tol=1e-15)


def _representation(stats, shape, prefix):
    groups = shape[0]*((shape[1]+127)//128)
    if (not isinstance(stats,dict) or stats['valid_weights'] != math.prod(shape) or
            stats['groups'] != groups or len(stats['endpoint_fraction']) != prefix or
            any(not _finite(v) or not 0<=v<=1 for v in stats['endpoint_fraction'])):
        raise ValueError('representation coverage mismatch')
    for name in ('used_code_counts','unique_decoded_sum_counts'):
        hist = stats[name]
        if (not hist or any(not str(k).isdigit() or not 1<=int(k)<=4**prefix or
                           type(n) is not int or n<=0 for k,n in hist.items()) or
                sum(hist.values()) != groups):
            raise ValueError('invalid realized-code histogram')
    ratio = stats['scale2_over_scale1']
    undefined = ratio['undefined']
    if type(undefined) is not int or not 0<=undefined<=groups:
        raise ValueError('invalid scale ratio coverage')
    values = [ratio[k] for k in ('min','median','max')]
    if (undefined==groups and values != [None]*3) or (undefined<groups and
            (any(not _finite(v) or v<0 for v in values) or values != sorted(values))):
        raise ValueError('invalid scale ratio summary')


def summarize(catalog, probe, results, *, prepared_hash, probe_hash):
    """All21 matrices, all231 rows; recompute paired ratios from raw FP64 energies."""
    if (results.get('schema') != 'harpq-representation-results-v1' or
            results.get('backend') != 'numpy_fp64_local' or
            results.get('prepared_sha256') != prepared_hash or
            results.get('protocol_sha256') != catalog['protocol_sha256'] or
            results.get('collection_sha256') != probe_hash or
            not re.fullmatch('[0-9a-f]{40}',results.get('source_commit','')) or
            results.get('inputs') != [dict(name=e['name'],sha256=e['sha256']) for e in probe['entries']]):
        raise ValueError('result source/probe identity mismatch')
    names = matrix_names()
    if [e['name'] for e in catalog['matrices']] != names or [e['name'] for e in probe['entries']] != names:
        raise ValueError('complete ordered matrix coverage required')
    entries = {e['name']:e for e in catalog['matrices']}
    expected = {(n,c,p) for n in names for c in CONDITIONS for p in (1,2)}
    expected.update((n,c,2) for n in names for c in REFERENCES)
    indexed,reference_energies = {},{}
    for row in results['rows']:
        key = (row['matrix'],row['condition'],row['prefix'])
        if type(row['prefix']) is not int or key not in expected or key in indexed:
            raise ValueError('duplicate/unexpected result row')
        name,condition,prefix = key
        entry = entries[name]
        candidate = condition in CONDITIONS
        artifact = entry['pairs'][condition]['metadata_sha256'] if candidate else entry['reference_sha256']
        if row['artifact_sha256'] != artifact or row['decode_dtype'] != ('float32' if candidate else 'float16'):
            raise ValueError('result artifact/dtype mismatch')
        metrics = row['metrics']
        for field in ('output_error_energy','reference_output_energy','diagonal_error_energy',
                      'weight_mse','positive_weight_mse','negative_weight_mse','signed_weight_bias'):
            value = metrics[field]
            if not _finite(value) or (field != 'signed_weight_bias' and value<0):
                raise ValueError('nonfinite/negative result metric')
        counts = [metrics[k] for k in ('positive_weights','negative_weights')]
        if any(type(v) is not int or v<0 for v in counts) or sum(counts)>math.prod(entry['shape']):
            raise ValueError('invalid signed weight counts')
        energy,reference,diagonal = (metrics[k] for k in
            ('output_error_energy','reference_output_energy','diagonal_error_energy'))
        if (not _same(metrics['output_relative_mse'],energy/reference if reference>0 else None) or
                not _same(metrics['full_to_diagonal_ratio'],energy/diagonal if diagonal>0 else None) or
                (name in reference_energies and not _same(reference,reference_energies[name]))):
            raise ValueError('derived metric/reference pairing mismatch')
        reference_energies[name] = reference
        if candidate:
            _representation(row['representation'],entry['shape'],prefix)
        elif row['representation'] is not None:
            raise ValueError('W4 reference cannot claim progressive code statistics')
        indexed[key] = row
    if set(indexed) != expected:
        raise ValueError('incomplete result coverage')
    traces = set()
    for trace in results['fit_traces']:
        key = (trace['matrix'],trace['condition'])
        values = trace['values']
        if (key in traces or len(values)!=17 or any(len(v)!=2 for v in values) or
                any(not _finite(v) or v<0 for row in values for v in row) or
                any(values[i][j]>values[i-1][j] for i in range(1,17) for j in range(2))):
            raise ValueError('invalid/duplicate frozen fit trace')
        traces.add(key)
    if traces != {(n,c) for n in names for c in CONDITIONS}:
        raise ValueError('incomplete frozen fit traces')

    def paired(condition,prefix,threshold):
        ratios = []
        for name in names:
            control = indexed[(name,'A05',prefix)]['metrics']['output_error_energy']
            energy = indexed[(name,condition,prefix)]['metrics']['output_error_energy']
            ratio = energy/control if control>0 and reference_energies[name]>0 else None
            if ratio is not None and not math.isfinite(ratio):
                raise ValueError('paired ratio overflow')
            ratios.append(dict(matrix=name,ratio=ratio))
        values = [r['ratio'] for r in ratios]
        available = all(v is not None for v in values)
        geometric = (0. if 0. in values else math.exp(math.fsum(math.log(v) for v in values)/len(values))) if available else None
        return dict(ratios=ratios,available=available,geometric_mean_ratio=geometric,
            worst_ratio=max(values) if available else None,threshold=threshold,
            geometric_pass=geometric<=threshold if available and threshold is not None else None,
            no_harm_pass=all(v<=1.05 for v in values) if available else None)

    conditions = {}
    for condition in CONDITIONS:
        prefixes = {str(p):paired(condition,p,THRESHOLDS[p] if condition!='A05' else None) for p in (1,2)}
        available = all(v['available'] for v in prefixes.values())
        passed = (all(v['geometric_pass'] and v['no_harm_pass'] for v in prefixes.values())
                  if available and condition!='A05' else None)
        conditions[condition] = {'pass':passed,'prefixes':prefixes}
    candidate_passes = [conditions[c]['pass'] for c in CONDITIONS if c!='A05']
    decision = 'PASS' if True in candidate_passes else ('UNAVAILABLE' if None in candidate_passes else 'FAIL')
    return dict(schema='harpq-representation-summary-v1',decision=decision,
        prepared_sha256=prepared_hash,collection_sha256=probe_hash,
        row_counts=dict(candidates=168,references=63,total=len(indexed)),conditions=conditions,
        w4_references={c:paired(c,2,None) for c in REFERENCES},
        limitations=['train-probe local diagnostic, not PPL','no native/streaming performance claim',
                     'balanced grid is not v2 compatible; no default promotion'])
