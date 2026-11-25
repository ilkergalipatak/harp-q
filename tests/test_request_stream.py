import unittest
from contextlib import contextmanager

from harpq.request_stream import serve_prompts


class RequestStreamTests(unittest.TestCase):
    def test_one_open_two_distinct_requests_and_immediate_delivery(self):
        trace = []
        @contextmanager
        def open_model():
            trace.append('open')
            def predict(prompt, on_token):
                trace.append(prompt)
                on_token(7)
                self.assertEqual(trace[-1],('token',prompt,1,7))
                on_token(9)
                return {'token_ids':[7,9]}
            try: yield predict
            finally: trace.append('close')
        prompts=['first','second']
        def publish(event):
            req=event['request']
            if event['event']=='token':
                trace.append(('token',prompts[req],event['position'],event['id']))
            else:
                self.assertEqual(event['result']['token_ids'],[7,9])
                trace.append(('done',prompts[req]))
        serve_prompts(prompts,open_model,publish,stream=True)
        self.assertEqual(trace,['open','first',('token','first',1,7),('token','first',2,9),('done','first'),
                                'second',('token','second',1,7),('token','second',2,9),('done','second'),'close'])

    def test_nonstream_keeps_legacy_rows_and_empty_request_rejected_before_open(self):
        @contextmanager
        def session():
            def infer(_,send):
                send(3)
                return {'token_ids':[3]}
            yield infer
        out=[]
        serve_prompts(['a'],session,out.append,stream=False)
        self.assertEqual(out,[{'token_ids':[3]}])
        for bad in ([],['a','  ']):
            with self.assertRaises(ValueError):
                serve_prompts(bad,lambda:self.fail('opened for invalid input'),out.append,stream=True)
