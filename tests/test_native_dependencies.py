"""Vendored native headers must remain byte-identical to their pinned sources."""
import hashlib
from pathlib import Path
import unittest


class NativeDependencyTests(unittest.TestCase):
    def test_pinned_headers_and_license(self):
        root = Path(__file__).resolve().parents[1] / "native" / "third_party"
        expected = {
            "nlohmann/json.hpp": "aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63",
            "nlohmann/LICENSE.MIT": "46a65cffd1ea955132d95a8dd921640714a8d6b537d2e4e482d31145ae95b603",
            "picosha2/picosha2.h": "b13c180161ffac8d0adc81e033e493c409457c4d1258ab9781ac80579ba3bdd8",
        }
        for name, digest in expected.items():
            with self.subTest(name=name):
                self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest)
