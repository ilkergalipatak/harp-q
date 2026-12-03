import unittest


class DownWindowTest(unittest.TestCase):
    def test_only_demanded_extent_after_its_own_coupled_groups_is_eligible(self):
        from harpq.down_window import identify
        coupled=lambda m:('coupled',m*4096,4096)
        down=[(0,8192),(8192,12288)]
        reads=[coupled(0),('tail',0,4096),coupled(1),('common',0,8192),
               coupled(2),coupled(3)]
        self.assertEqual(identify(reads,down,2,4096),{0:8192})
        for bad in [reads[:1]+[('common',32768,4096)]+reads[1:],
                    [coupled(0),('common',0,8192),coupled(1),*reads[4:]],
                    [*reads,('common',0,8192)],reads[:-1]]:
            with self.assertRaises(ValueError):identify(bad,down,2,4096)
