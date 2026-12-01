import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.mistral_transfer import split_ids, decision, model_ids, q4_schedule, checked_losses


class Transfer(unittest.TestCase):
    def test_portable_check_recomputes_bounds_and_rejects_changed_decision(self):
        from harpq.mistral_transfer import check_published_bounds
        rng=np.random.default_rng(12)
        rows={a:rng.uniform(1,3,(64,64)) for a in ('q4','control','fit')}
        out=decision(rows['fit'],rows['control'],rows['q4'])
        out['document_mean_suffix_nll']={a:x[:,16:].mean(1).tolist() for a,x in rows.items()}
        check_published_bounds(out)
        out['q4']['upper95_ppl_pct']+=.005
        with self.assertRaises(ValueError):check_published_bounds(out)

    def test_worker_wire_excludes_every_final_label_and_document_id(self):
        rows=[[str(i),str(i),'speech',[i]*64+[31999]] for i in range(64)]
        wire,labels=split_ids(rows)
        x=np.frombuffer(wire,'<i4').reshape(64,64)
        np.testing.assert_array_equal(x[:,63],np.arange(64))
        self.assertFalse((x==31999).any())
        self.assertTrue((labels[:,-1]==31999).all())
        self.assertEqual(labels.shape,(64,64))
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'worker.i32';p.write_bytes(wire)
            np.testing.assert_array_equal(model_ids(p,sha256(wire).hexdigest()),x)
            with self.assertRaises(ValueError):model_ids(p,'f'*64)
            surplus=wire+b'\x00'*4;p.write_bytes(surplus)
            with self.assertRaises(ValueError):model_ids(p,sha256(surplus).hexdigest())
        rows[-1][0]=rows[0][0]
        with self.assertRaises(ValueError):split_ids(rows)

    def test_score_uses_suffix_only_and_bootstraps_documents(self):
        losses=np.full((64,64),3.)
        fit=losses.copy();fit[:,:16]+=3;fit[:,16:]-=.2
        fit[::2,16:]+=.2
        out=decision(fit,losses,losses)
        self.assertTrue(out['advance'])
        self.assertAlmostEqual(out['original']['mean_nll'],-.1)
        # The lower 5% binomial count is 26 of 64, each worth −0.2 nat.
        self.assertAlmostEqual(out['original']['upper95_nll'],-26*.2/64)
        self.assertFalse(decision(losses,losses,losses)['advance'])
        self.assertFalse(decision(fit,losses,fit-.03)['advance'])
        with self.assertRaises(ValueError):decision(fit[:63],losses,losses)
        fit[1,24]=np.nan
        with self.assertRaises(ValueError):decision(fit,losses,losses)

    def test_q4_visits_screen_once_then_repeats_both_endpoints(self):
        self.assertEqual(q4_schedule(),[*range(64),63,0])

    def test_physical_reader_rejects_relabelled_or_alternative_panels(self):
        from harpq.mistral_transfer import physical_inputs
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/'other.i32';p.write_bytes(bytes(64*64*4))
            for view in ('transfer','development','unknown'):
                with self.assertRaises(ValueError):physical_inputs(p,view)

    def test_two_independent_target_reductions_survive_logit_offset(self):
        logits=np.array([[1000.,1001.,995.],[-999.,-997.,-998.]],dtype='f4')
        y=np.array([1,0])
        losses,error=checked_losses(logits,y)
        np.testing.assert_allclose(losses,[np.log(1+np.exp(-1)+np.exp(-6)),
                                           np.log(1+np.exp(1)+np.exp(2))])
        self.assertLess(error,1e-10)
        with self.assertRaises(ValueError):checked_losses(logits,np.array([1,3]))
