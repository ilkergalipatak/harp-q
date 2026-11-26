from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from mistral_tail import compare_window, summarize


class MistralTailTests(unittest.TestCase):
    def test_boundary_ties_and_real_target_do_not_redefine_error(self):
        teacher=np.array([[9,7,7,6],[3,4,2,1],[4,2,1,3]],np.float32)
        q=np.array([[1,2,3,4],[1,2,4,3],[1,2,3,4]],np.float32)
        r=compare_window(teacher,q,np.array([3,2,0]),sentinel=3,cutoff=3)
        self.assertEqual(r['tail'],[[0,3,4,3,0],[1,2,3,2,1]])
        self.assertEqual(r['sentinel'],[[0,4],[2,2]])
        self.assertEqual((r['matches'],r['correct'],r['teacher_correct']),(0,2,1))
        s=summarize([r,r])
        self.assertEqual((s['positions'],s['tail'],s['tail_windows'],s['tail_true_target']),(6,4,2,4))

    def test_tied_teacher_score_is_competition_rank_not_argmax_agreement(self):
        x=np.array([[6.,6.,0.]],np.float32)
        r=compare_window(x,x[:,[2,0,1]],np.array([1]),sentinel=1,cutoff=2)
        self.assertEqual((r['matches'],r['tail'],r['sentinel']),(0,[],[[0,1]]))

    def test_nonfinite_misaligned_or_invalid_labels_are_rejected(self):
        x=np.ones((2,4),np.float32)
        for a,b,y in ((x,x[:1],[0,1]),(x,x,[0,4]),(x,x,[0.5,1]),(x,x*np.nan,[0,1])):
            with self.subTest(y=y),self.assertRaises(ValueError):
                compare_window(a,b,np.asarray(y),sentinel=3,cutoff=3)
