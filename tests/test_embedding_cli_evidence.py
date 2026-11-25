from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from check_embedding_cli import compare
from harpq.embedding_rows import MISTRAL_INDEX
from harpq.repaired_envelope import DEMAND_TABLE


class RowCliProofTests(unittest.TestCase):
    def test_request_counters_and_events_are_bound_to_the_report(self):
        answer=dict(model='mistral-repaired',prefix=1,cache_mib=[704,256],prompt_tokens=4,
            prompt_groups=[4],token_ids=[8,9],traffic={'decode':{'ssd_physical':123}},
            ram_layout='compact',direct_source='extent',opening='demand',trusted_demand_sha256=DEMAND_TABLE)
        control=[dict(event='token',request=0,position=i,id=t) for i,t in enumerate([8,9],1)]
        control.append(dict(event='done',request=0,result=answer))
        trial=deepcopy(control);r=trial[-1]['result']
        r['embedding_rows']=dict(index_sha256=MISTRAL_INDEX,resident_table_bytes=0,h2d_bytes=81920,payload_bytes=81920)
        self.assertEqual(compare(control,trial,1,2)['tokens'],[8,9])
        for mutate in (lambda t:t[0].update(id=9),lambda t:t[-1]['result']['embedding_rows'].update(payload_bytes=0),
                       lambda t:t[-1]['result']['traffic']['decode'].update(ssd_physical=112)):
            changed=deepcopy(trial);mutate(changed)
            with self.assertRaises(ValueError):compare(control,changed,1,2)
