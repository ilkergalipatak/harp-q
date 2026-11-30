from itertools import combinations
import unittest
from harpq.k_place import attention_layout


class LayoutTests(unittest.TestCase):
    def test_max_attention_bytes_at_identical_two_tier_payloads(self):
        names=[f"blk.0.{r}.weight" for r in ("attn_q","attn_k","attn_v","attn_output","ffn_up","ffn_gate","ffn_down")]
        costs=dict(zip(names,[4,3,5,4,11,6,2]));base={n:("gpu" if i in (4,6) else "ram") for i,n in enumerate(names)}
        slots=attention_layout(costs,base)
        self.assertEqual(slots,attention_layout(dict(reversed(list(costs.items()))),base))
        for tier in ("gpu","ram"):
            self.assertEqual(sum(costs[n] for n in slots if slots[n]==tier),sum(costs[n] for n in base if base[n]==tier))
        subsets=[s for i in range(8) for s in combinations(names,i) if sum(costs[n] for n in s)==13]
        self.assertEqual(sum(costs[n] for n in names[:4] if slots[n]=="gpu"),
                         max(sum(costs[n] for n in s if n in names[:4]) for s in subsets))
        with self.assertRaises(ValueError):attention_layout(costs,{names[0]:"gpu"})
