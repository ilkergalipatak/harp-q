import importlib.util
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class WarmTraceTest(unittest.TestCase):
    def test_warm_driver_once_but_keep_only_measured_addresses(self):
        source=Path(__file__).resolve().parents[1]/'scripts/observe_exchange_addresses.py'
        for warm,expected in ((False,['warm','start','measure','end']),(True,['start','warm','measure','end'])):
            order=[];e=SimpleNamespace(bank=SimpleNamespace(fd=[2,3]));b=SimpleNamespace(b=SimpleNamespace(fd=1))
            def history(*args,**kwargs):
                measure=not args[-1]['warm'];order.append('measure' if measure else 'warm')
                self.assertEqual('probe' in kwargs,measure)
                if measure:kwargs['probe'].begin(0);kwargs['probe'].finish(0,1,2)
            packed=SimpleNamespace(history=history)
            def run(block,swap):
                for iswarm in (True,False):packed.history(e,b,None,None,None,None,dict(row=40,warm=iswarm))
            driver=SimpleNamespace(stream_start=lambda _:order.append('start') or 0,stream_stop=lambda:order.append('end') or 0)
            spec=importlib.util.spec_from_file_location('observer',source);mod=importlib.util.module_from_spec(spec)
            with patch.dict(sys.modules,run_packed_thin=packed,run_ram_exchange=SimpleNamespace(run=run)):
                spec.loader.exec_module(mod)
            with tempfile.TemporaryDirectory() as temp,patch.dict(os.environ,SP=temp,HARP_EXCHANGE_GUARDED='0'),\
                 patch.object(mod,'H',return_value='701611f99c29d373b55ad1a3981bebe943dc69548718583f1506a4524db805a0'),\
                 patch.object(mod.ctypes,'CDLL',return_value=driver):
                prev=os.getcwd()
                try:
                    os.chdir(temp);mod.observe(0,warm_cupti=warm)
                    self.assertEqual(Path('addresses.jsonl').read_text(),'[40,0,1,2,[]]\n')
                finally:os.chdir(prev)
            self.assertEqual(order,expected)
