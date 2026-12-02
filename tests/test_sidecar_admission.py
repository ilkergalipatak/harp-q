import hashlib
from pathlib import Path
import tempfile
import unittest
from harpq.sidecar_admission import inventory


class SidecarAdmission(unittest.TestCase):
    def test_repair_replays_only_observed_suffix_before_next_emission(self):
        from harpq.sidecar_admission import decode_events,replay_id
        events=decode_events(True)
        self.assertEqual([s for s,replay in events if not replay],[0,16,17,18,19])
        self.assertEqual(events[-3:],[(17,True),(18,True),(19,False)])
        self.assertEqual(replay_id(list(range(19)),18),[18])
        with self.assertRaises(ValueError):replay_id(list(range(18)),18)
        self.assertFalse(any(replay for _,replay in decode_events(False)))

    def test_same_request_switches_only_for_two_decode_steps(self):
        from harpq.sidecar_admission import decode_side
        self.assertEqual([decode_side('good','window',p) for p in (0,16,17,18,19)],
                         ['good','good','window','window','good'])

    def test_decode_absence_is_not_a_partial_fetch_or_failed_check(self):
        from harpq.sidecar_admission import lower_only
        self.assertTrue(lower_only(True,{},[]))
        self.assertFalse(lower_only(False,{},[]))
        self.assertFalse(lower_only(True,{},[(0,12288)]))
        self.assertFalse(lower_only(True,{3:b'x'},[]))

    def test_install_reads_every_byte_but_request_only_checks_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'down.mbl1';p.write_bytes(b'1234')
            cat={'down':{'sha':hashlib.sha256(b'1234').hexdigest()}}
            self.assertEqual(inventory(p.parent,cat,4,'whole'),(['down'],4))
            p.write_bytes(b'bad!')
            self.assertEqual(inventory(p.parent,cat,4,'selected'),(['down'],0))
            with self.assertRaises(ValueError):inventory(p.parent,cat,4,'whole')
            p.unlink()
            self.assertEqual(inventory(p.parent,cat,4,'selected'),([],0))
            with self.assertRaises(FileNotFoundError):inventory(p.parent,cat,4,'whole')

    def test_invalid_size_or_link_is_not_optional_absence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'a.mbl1';cat={'a':{'sha':'0'*64}}
            p.write_bytes(b'bad')
            with self.assertRaises(ValueError):inventory(root,cat,4,'selected')
            (root/'b').write_bytes(b'1234');p.unlink();p.symlink_to(root/'b')
            with self.assertRaises(ValueError):inventory(root,cat,4,'selected')
