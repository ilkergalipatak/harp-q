"""The native evidence runner must never silently fall back to CPU/AUTO."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location('calibrated_native_gate',
    Path(__file__).resolve().parents[1] / 'scripts' / 'check_calibrated_native.py')
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


class NativeCalibrationGateTest(unittest.TestCase):
    def test_explicit_values_with_both_cmake_types(self):
        for cache_type in ('STRING', 'UNINITIALIZED'):
            cache = '\n'.join(f'{key}:{cache_type}={value}' for key,value in (
                ('HARPQ_ENABLE_CUDA','ON'), ('CMAKE_CUDA_ARCHITECTURES','89'),
                ('CMAKE_CUDA_HOST_COMPILER','/usr/bin/g++-12')))
            gate.verify_native_cache(cache)
            for old,new in (('=ON','=AUTO'),('=ON','=OFF'),('=89','=86'),
                            ('=89','=89;90'),('g++-12','g++-13')):
                with self.subTest(cache_type=cache_type, replacement=new):
                    with self.assertRaises(ValueError):
                        gate.verify_native_cache(cache.replace(old,new))

    def test_comments_and_missing_fields_do_not_pass(self):
        for cache in ('', '# HARPQ_ENABLE_CUDA:STRING=ON',
                      '// HARPQ_ENABLE_CUDA:STRING=ON', 'HARPQ_ENABLE_CUDA:STRING=ON'):
            with self.assertRaises(ValueError):
                gate.verify_native_cache(cache)


if __name__ == '__main__':
    unittest.main()
