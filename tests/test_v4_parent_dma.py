import unittest
from harpq.v4_parent_dma import pack_during_upload


class ParentDMATest(unittest.TestCase):
    def test_pending_until_pack_returns_then_host_safe(self):
        state=['free'];query=iter([False,True]).__next__
        def start():state[0]='dma';return 42
        def pack():self.assertEqual(state[0],'dma');return 'validated'
        def fence():state[0]='free'
        self.assertEqual(pack_during_upload(start,pack,fence,query),(42,'validated',(False,True)))
        self.assertEqual(state,['free'])

    def test_release_even_when_reader_fails_or_issue_raises(self):
        def fail():raise IOError('failed')
        for issue,pack in ((lambda:42,fail),(fail,lambda:1)):
            done=[]
            with self.assertRaises(IOError):pack_during_upload(issue,pack,lambda:done.append(1))
            self.assertEqual(done,[1])
