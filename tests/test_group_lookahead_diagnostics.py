import importlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harpq import exchange_addresses, stream_spans
from harpq.integrity import sha256_file


class DisjointWitnessTest(unittest.TestCase):
    def test_gpu_and_read_covering_the_same_proof_are_not_subtracted_twice(self):
        with patch.dict(sys.modules,exchange_addresses=exchange_addresses,stream_spans=stream_spans):
            diagnose=importlib.import_module('scripts.diagnose_group_lookahead').diagnose
        with TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'w.ahead';p.mkdir()
            pins={};temporal=[[] for _ in range(9)];addresses=[];gpu=[]
            for i in range(18):
                start=100_000_000*(1+i);j=i%9;events=[]
                ticks=[start+10_000_000*k for k in range(6)]
                addresses.append([40+i//9,j,ticks[2],ticks[3],[],ticks])
                for m in range(448):
                    a=ticks[2]+24*m
                    events.extend([('read',8*m,m%2,a,a+8),('verify',8*m,0,a+6,a+15),
                                   ('verify',8*m,1,a+15,a+19)])
                    if m%2==0 and j not in (4,5,6):events.append(('verify',8*m,2,a+19,a+22))
                temporal.append(events);a=ticks[2]
                gpu.append(f'{a+7}\t{a+10}\t0\tcompute\n')
            for key,name,rows in [('addresses','addresses.jsonl',addresses),('temporal','temporal.jsonl',temporal)]:
                (p/name).write_text(''.join(json.dumps(row)+'\n' for row in rows));pins[key]=sha256_file(p/name)
            (p/'gpu.tsv').write_text(''.join(gpu));pins['gpu']=sha256_file(p/'gpu.tsv')
            (root/'witness.json').write_text(json.dumps({'arms':{'ahead':{'pins':pins}}}))
            actual=diagnose(root)['means']['ahead']
            self.assertEqual(actual,dict(base_proof_ms=(7*448-2)/1e6,mid_proof_ms=4*448/1e6,
                             tail_proof_ms=3*224*5/8/1e6,coupled_read_only_ms=6*448/1e6))
            (p/'gpu.tsv').write_text('')
            with self.assertRaises(AssertionError):diagnose(root)
