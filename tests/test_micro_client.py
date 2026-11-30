import copy
from pathlib import Path
import socket
import sys
import tempfile
import unittest

from harpq.anchor_wire import encode_request
from harpq.micro_client import candidate_receipt


GPU = 'GPU-00000000-0000-0000-0000-000000000001'
REQ = encode_request(list(range(16)), 4, 'own')


class CandidateTests(unittest.TestCase):
    def test_q4_receives_only_the_registered_four_step_prompt(self):
        from harpq.micro_client import q4_request
        from hashlib import sha256
        from unittest.mock import patch
        with patch('harpq.micro_client.WIKI_REQUEST_SHA',sha256(REQ.encode()).hexdigest()):
            self.assertEqual(q4_request(REQ+'\n'),REQ)
            for other in (REQ+' 17',REQ.replace('15','16'),REQ.replace('4 ','3 ',1)):
                with self.assertRaises(ValueError):q4_request(other)

    def fixture(self):
        raw = dict(pid=11, peer=11, gpu=GPU, hello=f'CLIENT 11 {GPU}', reply='IDENTITY',
                   mode='identity', client_cap_mib=None, rc=0, request=REQ, launch=1,
                   events=[['READY 2', 3], ['TOKEN 0 15 7 4', 5], ['TOKEN 1 7 2 6', 7]])
        model = dict(gpu=GPU, budget='small', placement='row', mode='scan', up_band_pages=8,
                     threads=8, host_admission=dict(gib=2), client_witness='a'*64,
                     panels={'own':dict(prefill=dict(inputs=list(range(16)), predictions=[0]*15+[7]),
                                        steps=[dict(input=7, next=2)])})
        return raw, model

    def test_identity_cannot_be_presented_as_memory_or_timing_evidence(self):
        raw, model = self.fixture()
        result = candidate_receipt(raw, model, 2, 'a'*64)
        self.assertEqual(result['tokens'], [7, 2])
        self.assertIsNone(result['client_cap_mib'])
        self.assertFalse(result['comparison_eligible'])

    def test_wrong_process_policy_gpu_prompt_and_unobserved_token_are_rejected(self):
        raw, model = self.fixture()
        for patch in (dict(peer=12),dict(rc=1),dict(mode='cap'),dict(client_cap_mib=2560)):
            with self.assertRaises(ValueError): candidate_receipt(dict(raw,**patch),model,2,'a'*64)
        for key, value in [('gpu','other'),('client_witness','b'*64),('threads',1),('up_band_pages',1)]:
            with self.assertRaises(ValueError): candidate_receipt(raw,{**model,key:value},2,'a'*64)
        for key in ('inputs','predictions','steps'):
            altered=copy.deepcopy(model)
            if key=='steps': altered['panels']['own']['steps'][0]['next']=3
            else: altered['panels']['own']['prefill'][key][-1]=3
            with self.assertRaises(ValueError): candidate_receipt(raw,altered,2,'a'*64)

    def test_cap_needs_native_kernel_stable_server_and_only_the_model_pid(self):
        raw,model=self.fixture()
        pre=dict(gpu=GPU,server=40,start=100,pipe='/private/test/mps',pipe_inode=80,limit='2560M',clients='')
        raw.update(mode='cap',reply='CODES 0 2 0',client_cap_mib=2560,kernel='6.8.0-generic',
                   pre=pre,post=dict(pre,clients='11'))
        self.assertEqual(candidate_receipt(raw,model,2,'a'*64)['client_cap_mib'],2560)
        for patch in (dict(kernel='6.6.87-microsoft-standard-WSL2'),dict(post=dict(pre,clients='11 12')),
                      dict(post=dict(pre,clients='11',start=200)),dict(pre=dict(pre,clients='12'))):
            with self.assertRaises(ValueError):candidate_receipt(dict(raw,**patch),model,2,'a'*64)

    @unittest.skipUnless(sys.platform.startswith('linux') and hasattr(socket,'SO_PASSCRED'),
                         'Linux kernel-authenticated seqpacket is required')
    def test_actual_child_credentials_and_executable(self):
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        try: from anchor_live_client import capture
        finally: sys.path.pop(0)
        child = ("import os,socket,sys;sys.stdin.read();"
                 "s=socket.socket(fileno=int(os.environ['HARPQ_ADMISSION_FD']));"
                 f"s.send(f'CLIENT {{os.getpid()}} {GPU}'.encode());"
                 "assert s.recv(2)==b'I';s.send(b'IDENTITY')")
        with tempfile.TemporaryDirectory() as tmp:
            raw=dict(events=[],horizon=4)
            capture([sys.executable,'-c',child],REQ,GPU,'identity',None,Path(tmp),raw,lambda *args:None)
        self.assertEqual(raw['rc'],0)
        self.assertEqual(raw['peer'],raw['pid'])
        self.assertEqual(Path(raw['live_exe']).resolve(),Path(sys.executable).resolve())
        self.assertIsNone(raw['client_cap_mib'])
