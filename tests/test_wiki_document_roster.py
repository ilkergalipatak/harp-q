import unittest
from harpq.wiki_document_roster import heading_offsets, coverage


class DocumentRoster(unittest.TestCase):
    def test_subheadings_and_equations_are_not_new_articles(self):
        rows = ['', ' = Ünicode = \n', '', ' = = A section = = \n', '', 'paragraph', '= a / b =',
                'continued', '', ' = β = ', '', 'end']
        text = '\n\n'.join(rows)
        self.assertEqual(heading_offsets(rows), [text.index(' = Ünicode'), text.index(' = β')])
        with self.assertRaises(ValueError):
            heading_offsets(['unassigned text', '', '= First =', '', 'rest'])

    def test_crossing_input_history_and_decode_targets_are_counted_separately(self):
        # Row 0 ends *at* the second article boundary, and does not touch it.
        # Row 1 crosses it, but all its last 48 targets are in article 1.
        v = coverage([0,100,200,400], [35,90,225], [0,1], block=1)
        self.assertEqual(v['full']['crossing'], 1)
        self.assertEqual(v['selected']['docs'], [0,1])
        self.assertEqual(v['selected']['crossing'], 1)
        self.assertEqual(v['decode_targets']['crossing'], 0)
        self.assertEqual(v['decode_targets']['hits'], [1,1,0])
        self.assertEqual(v['cross_block_docs'], [0])
        self.assertEqual(v['selected_also_in_other_windows'], [])
        for bad in ([2,2], [3], [-1]):
            with self.assertRaises(ValueError):
                coverage([0,100,200,400], [35,90,225], bad, block=1)
