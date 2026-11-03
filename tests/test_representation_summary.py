from copy import deepcopy
import unittest

from harpq.representation_protocol import matrix_names
from harpq.representation_summary import summarize


def fixture():
    names = matrix_names()
    catalog = dict(protocol_sha256='a'*64,matrices=[dict(name=n,shape=[1,128],
        reference_sha256='b'*64,pairs={c:{'metadata_sha256':'c'*64} for c in ('A05','A10','S05','S10')})
        for n in names])
    probe = dict(entries=[dict(name=n,sha256='d'*64) for n in names])
    results = dict(schema='harpq-representation-results-v1',backend='numpy_fp64_local',
        source_commit='e'*40,prepared_sha256='f'*64,protocol_sha256='a'*64,
        collection_sha256='0'*64,inputs=deepcopy(probe['entries']),rows=[],fit_traces=[])
    for n in names:
        for c in ('A05','A10','S05','S10','rtn4','grid_rtn4','gptq4'):
            candidate = c in ('A05','A10','S05','S10')
            if candidate:
                results['fit_traces'].append(dict(matrix=n,condition=c,values=[[0.,0.]]*17))
            for p in ((1,2) if candidate else (2,)):
                error = (2 if p==1 else 1)*(1 if c=='A05' else .8)
                results['rows'].append(dict(matrix=n,condition=c,prefix=p,
                    artifact_sha256=('c' if candidate else 'b')*64,
                    decode_dtype='float32' if candidate else 'float16',
                    metrics=dict(output_error_energy=error,reference_output_energy=10.,
                        output_relative_mse=error/10,diagonal_error_energy=2.,
                        full_to_diagonal_ratio=error/2,weight_mse=.1,signed_weight_bias=-.01,
                        positive_weight_mse=.2,negative_weight_mse=.1,positive_weights=64,negative_weights=64),
                    representation=(dict(groups=1,valid_weights=128,used_code_counts={'4':1},
                        unique_decoded_sum_counts={'4':1},endpoint_fraction=[.5]*p,
                        scale2_over_scale1=dict(min=1.,median=1.,max=1.,undefined=0)) if candidate else None)))
    return catalog,probe,results


def change_energy(row,error=None,reference=None):
    m = row['metrics']
    if error is not None:
        m['output_error_energy'] = error
    if reference is not None:
        m['reference_output_energy'] = reference
    m['output_relative_mse'] = m['output_error_energy']/m['reference_output_energy'] if m['reference_output_energy'] else None
    m['full_to_diagonal_ratio'] = m['output_error_energy']/m['diagonal_error_energy']


class RepresentationSummaryTests(unittest.TestCase):
    def run_summary(self,catalog,probe,results):
        return summarize(catalog,probe,results,prepared_hash='f'*64,probe_hash='0'*64)

    def test_complete_paired_gate_and_all_references(self):
        result = self.run_summary(*fixture())
        self.assertEqual(result['row_counts'],dict(candidates=168,references=63,total=231))
        self.assertEqual(set(result['conditions']),{'A05','A10','S05','S10'})
        for condition in ('A10','S05','S10'):
            self.assertTrue(result['conditions'][condition]['pass'])
            self.assertAlmostEqual(result['conditions'][condition]['prefixes']['1']['geometric_mean_ratio'],.8)
            self.assertEqual(len(result['conditions'][condition]['prefixes']['2']['ratios']),21)
        self.assertEqual(set(result['w4_references']),{'rtn4','grid_rtn4','gptq4'})

    def test_single_bad_matrix_cannot_hide_in_geometric_mean(self):
        catalog,probe,results = fixture()
        row = next(r for r in results['rows'] if r['condition']=='A10' and r['prefix']==2)
        change_energy(row,1.06)
        condition = self.run_summary(catalog,probe,results)['conditions']['A10']
        self.assertFalse(condition['pass'])
        self.assertTrue(condition['prefixes']['2']['geometric_pass'])
        self.assertFalse(condition['prefixes']['2']['no_harm_pass'])

    def test_zero_numerator_is_valid_but_zero_denominators_block(self):
        catalog,probe,results = fixture()
        row = next(r for r in results['rows'] if r['condition']=='A10')
        change_energy(row,0.)
        condition = self.run_summary(catalog,probe,results)['conditions']['A10']
        self.assertEqual(condition['prefixes']['1']['geometric_mean_ratio'],0.)
        self.assertTrue(condition['pass'])
        change_energy(results['rows'][0],0.)  # A05 prefix1 denominator
        condition = self.run_summary(catalog,probe,results)['conditions']['A10']
        self.assertIsNone(condition['pass'])
        self.assertIsNone(condition['prefixes']['1']['geometric_mean_ratio'])
        catalog,probe,results = fixture()
        for row in results['rows'][:11]:
            change_energy(row,reference=0.)
        self.assertIsNone(self.run_summary(catalog,probe,results)['conditions']['S10']['pass'])

    def test_missing_duplicate_identity_and_hash_fail_closed(self):
        for mutation in ('missing','duplicate','input','artifact','dtype','backend','prepared','trace'):
            with self.subTest(mutation=mutation):
                catalog,probe,results = fixture()
                if mutation=='missing': results['rows'].pop()
                elif mutation=='duplicate': results['rows'][-1] = deepcopy(results['rows'][0])
                elif mutation=='input': results['inputs'][0]['sha256'] = '1'*64
                elif mutation=='artifact': results['rows'][0]['artifact_sha256'] = '2'*64
                elif mutation=='dtype': results['rows'][0]['decode_dtype'] = 'float16'
                elif mutation=='backend': results['backend'] = 'cuda'
                elif mutation=='prepared': results['prepared_sha256'] = '3'*64
                elif mutation=='trace': results['fit_traces'].pop()
                with self.assertRaises(ValueError): self.run_summary(catalog,probe,results)

    def test_derived_metrics_nonfinite_and_reference_pairing_rejected(self):
        for mutation in ('relative','diagonal','nan','negative','reference','padding'):
            with self.subTest(mutation=mutation):
                catalog,probe,results = fixture()
                row = results['rows'][0]
                if mutation=='relative': row['metrics']['output_relative_mse'] *= 2
                elif mutation=='diagonal': row['metrics']['full_to_diagonal_ratio'] *= 2
                elif mutation=='nan': row['metrics']['weight_mse'] = float('nan')
                elif mutation=='negative': change_energy(row,-1.)
                elif mutation=='reference': change_energy(row,reference=20.)
                elif mutation=='padding': row['representation']['valid_weights'] += 1
                with self.assertRaises(ValueError): self.run_summary(catalog,probe,results)
