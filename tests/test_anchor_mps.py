import unittest
from harpq.anchor_mps import native_only,client_limit,check_exchange


class NativeCap(unittest.TestCase):
    def test_real_child_must_identify_itself_and_cannot_turn_wsl_identity_into_a_cap(self):
        gpu='GPU-ed8618eb-07d2-c13f-78c3-19648faf90b8';hello=f'CLIENT 123 {gpu}'
        self.assertIsNone(check_exchange('identity',hello,'IDENTITY',123,123,gpu))
        self.assertEqual(check_exchange('cap',hello,'CODES 0 2 0',123,123,gpu),2560)
        for mode,response,pid,peer in [('identity','CODES 0 2 0',123,123),('cap','IDENTITY',123,123),
                                       ('cap','CODES 0 0 0',123,123),('cap','CODES 0 2 0',124,123),
                                       ('cap','CODES 0 2 0',123,124)]:
            with self.assertRaises(ValueError):check_exchange(mode,hello,response,pid,peer,gpu)
    def test_wsl_is_not_native_linux_even_if_cuda_is_available(self):
        for osname,kernel in [('Linux','6.6.12-microsoft-standard-WSL2'),('Darwin','25.1')]:
            with self.assertRaises(ValueError):native_only(osname,kernel)
        native_only('Linux','6.8.0-90-generic')

    def test_report_binds_one_server_a_live_client_and_actual_limit(self):
        self.assertEqual(client_limit('100','54\n99','2560.00 MB',99),100)
        for server,clients,limit in [('100\n101','99','2560M'),('100','199','2560M'),
                                     ('100','99','2500M'),('100','99','Unlimited')]:
            with self.assertRaises(ValueError):client_limit(server,clients,limit,99)
