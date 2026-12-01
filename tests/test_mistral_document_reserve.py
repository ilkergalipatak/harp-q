import unittest
from harpq.mistral_document_reserve import roster


class Reserve(unittest.TestCase):
    def test_disjoint_docs_grams_no_join_and_independent_of_order(self):
        def seq(k):return list(range(k*100,k*100+65))
        rows=[(str(i),str(i),'news',seq(i)) for i in range(7)]
        rows += [('new','7','news',seq(3)),('5','8','news',seq(8)),('tiny','9','news',[1]*10)]
        result=roster(rows,[seq(0)],2,2)
        self.assertEqual(result,roster(reversed(rows),[seq(0)],2,2))
        allrows=result['screen']+result['reserve']
        self.assertEqual(len(result['screen']),2)
        self.assertEqual(len({r[0] for r in allrows}),len(allrows))
        self.assertEqual(len({tuple(r[3]) for r in allrows}),len(allrows))
        self.assertNotIn(seq(0),[r[3] for r in allrows])
        with self.assertRaises(ValueError):roster(rows,[seq(0)],6,4)
