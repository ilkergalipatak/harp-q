import unittest
from harpq.anchor_mps import native_only,client_limit


class NativeCap(unittest.TestCase):
    def test_wsl_is_not_native_linux_even_if_cuda_is_available(self):
        for osname,kernel in [('Linux','6.6.12-microsoft-standard-WSL2'),('Darwin','25.1')]:
            with self.assertRaises(ValueError):native_only(osname,kernel)
        native_only('Linux','6.8.0-90-generic')

    def test_report_binds_one_server_a_live_client_and_actual_limit(self):
        self.assertEqual(client_limit('100','54\n99','2560.00 MB',99),100)
        for server,clients,limit in [('100\n101','99','2560M'),('100','199','2560M'),
                                     ('100','99','2500M'),('100','99','Unlimited')]:
            with self.assertRaises(ValueError):client_limit(server,clients,limit,99)
