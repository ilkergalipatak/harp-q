from hashlib import sha256
import unittest

from harpq.gate_table_receipt import summarize


def rows():
    result = []
    for case in ('full','no-table','no-w4','no-w6','no-w8'):
        cold = True
        for i in (1,31):
            n = f'model.layers.{i}.mlp.gate_proj'
            for d in ((1,2,3,4) if case=='full' else (4,)):
                used = {'full':d,'no-table':2,'no-w4':1,'no-w6':2,'no-w8':3}[case]
                seen = [f'{n}.{j}' for j in range(used)]
                if case in ('no-w4','no-w6','no-w8'): seen.append(f'{n}.{used}')
                read = 0
                if cold and d>=3 and case!='no-w4':
                    seen.insert(2,'table.page')
                    if case!='no-table': read=4096
                sent = 320 if cold and used>=3 else 0
                if read: cold=False
                result.append(dict(case=case,name=n,request=d,used=used,opens=seen,
                    stage_file=(16056320,31195136,46333952,61472768)[used-1],
                    stage_h2d=(15597568,30277632,44957696,59637760)[used-1],
                    table_file=read,table_h2d=sent,max_abs=.000001,row_rel=.0000001,
                    output=sha256(bytes([i,used])).hexdigest()))
    return result


class DeviceReceipt(unittest.TestCase):
    def test_all_physical_fallbacks_are_bitwise_full_lower_prefix_and_charged(self):
        summary = summarize(rows())
        self.assertEqual((summary['requests'],summary['fallbacks'],summary['scalars']), (16,8,917504))
        self.assertEqual((summary['table_file'],summary['table_h2d']), (12288,640))

    def test_rejects_changed_fallback_output_billing_order_and_duplicate(self):
        for key, val in [('output','f'*64),('stage_h2d',1),('table_file',4096),
                         ('opens',[]),('row_rel',float('nan')),('case','full')]:
            samples = rows()
            samples[-1][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                summarize(samples)
