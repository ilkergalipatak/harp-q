"""Bit-exact host regression for the eight selected Granite gate weights."""
import struct
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
PROBE = r'''
#include "granite_gate8.hpp"
#include <cstdint>
#include <cstring>
#include <iostream>

int main() {
    float terms[8];
    std::uint32_t word;
    static_assert(sizeof(word) == sizeof(float));
    for (float& term : terms) {
        if (!(std::cin >> std::hex >> word)) return 1;
        std::memcpy(&term, &word, sizeof(term));
    }
    float sum = gn::gate8_denominator(terms);
    std::memcpy(&word, &sum, sizeof(word));
    std::cout << std::hex << word << '\n';
}
'''


def fp32_word(value):
    return struct.unpack('>I', struct.pack('>f', value))[0]


def fp32_value(word):
    return struct.unpack('>f', struct.pack('>I', word))[0]


class GraniteGateDenominatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.probe = Path(tmp.name) / 'gate8'
        subprocess.run(
            ['c++', '-std=c++17', '-I', str(ROOT / 'native/src'), '-x', 'c++',
             '-', '-o', cls.probe], input=PROBE, text=True, check=True,
        )

    def denominator_word(self, words):
        self.assertEqual(len(words), 8)
        result = subprocess.run(
            [self.probe], input=' '.join(f'{word:x}' for word in words),
            capture_output=True, text=True, check=True,
        )
        return int(result.stdout, 16)

    def test_positive_sub_ulp_terms_use_strided_half_tree(self):
        # Serial gives 0x3f800000; adjacent pairs give 0x3f800002.
        terms = [1.0] + [2.0**-24] * 5 + [2.0**-25] * 2
        self.assertEqual(self.denominator_word(list(map(fp32_word, terms))), 0x3f800003)

    def test_exact_sums_include_all_eight_ranks(self):
        for name, terms, total in (
            ('ordinary', [1., .5, .25, .125, .0625, .03125, .015625, .015625], 2.),
            ('equal', [1.] * 8, 8.),
            ('last rank only', [0.] * 7 + [.5], .5),
        ):
            with self.subTest(name=name):
                self.assertEqual(self.denominator_word(list(map(fp32_word, terms))), fp32_word(total))

    def test_selected_model_row_preserves_fifth_bf16_gate(self):
        # GPU 0 CUDA expf(logit - max) words for selected logits 1.8046875, 1.7734375,
        # 1.375, 0.77734375, 0.7734375, 0.3515625, -0.0947265625, -0.35546875.
        # Preserve the capture: host expf can move the fifth gate across a BF16 midpoint.
        terms = [0x3f800000, 0x3f781fab, 0x3f269516, 0x3eb74614,
                 0x3eb68f2a, 0x3e6f7356, 0x3e193f7f, 0x3dec2621]
        denom = self.denominator_word(terms)
        self.assertEqual(denom, 0x40755436)
        gate = fp32_word(fp32_value(terms[4]) / fp32_value(denom))
        self.assertEqual(gate, 0x3dbe8000)  # exact BF16 midpoint; serial gives 0x3dbe8001
        self.assertEqual((gate + 0x7fff + ((gate >> 16) & 1)) >> 16, 15806)
