import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from harpq.anchor_wire import encode_request,score_events
from harpq.k_wire import validate_input


class LongWireTest(unittest.TestCase):
    def test_lookup_counts_consume_16_prefill_rows_then_one_per_observed_decode(self):
        from audit_k_curve import vocab_rows
        self.assertEqual(vocab_rows(8),[[23,16],[32000,128]])
        self.assertEqual(vocab_rows(48),[[63,16],[32000,128]])
        self.assertEqual(vocab_rows(1),[[16,16],[32000,128]])
        with self.assertRaises(ValueError):vocab_rows(49)

    def test_paired_summary_never_fills_eos_or_uses_unmatched_intervals(self):
        from audit_k_curve import paired
        rows={}
        for j in (0,1):
            for r in (0,2):
                for mode in ("own","common"):
                    for arm,first,gap in (("packet",20,8),("q4",10,10)):
                        n=8 if (j,r,mode,arm)==(0,0,"own","packet") else 48
                        rows[f"v{j}-g2-r{r}-{mode}-{arm}"]=dict(arrival_ns=[first+i*gap for i in range(n)],
                            tokens=[3]*n,stop="eos" if n==8 else "horizon",read=[100]*(n-1))
        s=paired(rows)
        self.assertEqual(s["warm"]["packet"]["intervals"],s["warm"]["q4"]["intervals"])
        self.assertEqual(s["milestones"][48]["wins"],7);self.assertFalse(s["wins_at_48"])
        self.assertEqual([s["histories"][m]["end_48"]["n"] for m in ("own","common")],[3,4])
        self.assertEqual(s["histories"]["own"]["end_48"]["wins"],3)
        self.assertEqual(s["pairs"]["v0-g2-r0-own"]["through_last"],7)
        self.assertTrue(s["warm_pass"]);self.assertFalse(s["short_gate"])

    def test_common_loss_uses_actual_next_tokens_not_the_fed_position(self):
        from audit_k_curve_control import shared_loss
        seq=np.arange(65,dtype=np.int64)
        logits=np.zeros((48,32000),np.float32)
        logits[np.arange(48),seq[16:64]]=12
        self.assertLess(shared_loss(logits,seq),.19)
        self.assertGreater(shared_loss(logits,seq+1),12)
        with self.assertRaises(ValueError):shared_loss(logits,seq[:63])

    def test_crossings_compare_only_observed_arrivals_and_ties_do_not_win(self):
        from harpq.k_curve import crossover
        self.assertEqual(crossover([2,4,7,8,9],[1,5,7,9,11,13]),(2,4,5))
        self.assertEqual(crossover([2,4,8],[1,5,7]),(2,None,3))
        self.assertEqual(crossover([2],[1]),(None,None,1))
        for bad in ([],[0],[1,1],[float("nan")]):
            with self.assertRaises(ValueError):crossover(bad,[1,2])

    def test_raw_48_score_bound_and_cpu_samples_follow_observed_eos(self):
        from audit_anchor_wire import read_score_rows
        from harpq.integrity import sha256_file
        from harpq.k_spin import BASE,warm_cpu
        rec=dict(ticks=[[12,i,0] for i in range(3)],hz=100,policy="default",env=BASE)
        self.assertEqual(warm_cpu(rec,"default",12,count=3),[10])
        with self.assertRaises(ValueError):warm_cpu(rec,"default",12,count=49)
        with TemporaryDirectory() as d:
            p=Path(d)/"scores.npy";np.save(p,np.zeros((48,32000),np.float32))
            self.assertEqual(read_score_rows(p,sha256_file(p),48).shape,(48,32000))
            with self.assertRaises(ValueError):read_score_rows(p,sha256_file(p),32)

    def test_curves_require_a_sealed_predecessor_with_eight_actual_warm_wins(self):
        from launch_k_wire import curve_qualified,KEEP_PARENT,SEAL
        proof=dict(primary=KEEP_PARENT,fixture=SEAL,summary=dict(warm_pass=True,pairs=[.12]*8))
        self.assertTrue(curve_qualified(proof))
        for bad in (proof|{"fixture":"other"},proof|{"summary":{"warm_pass":True,"pairs":[.12]*7+[0]}}):
            self.assertFalse(curve_qualified(bad))

    def test_real_48_step_history_no_future_labels_on_greedy_path(self):
        row=list(range(10,75))
        for h in ("own","common"):
            req=encode_request(row,48,h)
            self.assertEqual(len(req.split()),17 if h=="own" else 64)
            validate_input(req.encode(),row,h,48)
            with self.assertRaises(ValueError):validate_input(req.encode(),row,h)
            events=[("READY 1",2)]
            for j in range(48):
                fed=row[15+j] if h=="common" or not j else 99
                events.append((f"TOKEN {j} {fed} 99 {4*j+3}",4*j+4))
            self.assertEqual(score_events(0,events,req,h)["stop"],"horizon")
            with self.assertRaises(ValueError):score_events(0,events[:-1],req,h)
        with self.assertRaises(ValueError):encode_request(row,49,"common")

    def test_a_short_stream_is_allowed_only_for_observed_eos(self):
        row=[11]*65;req=encode_request(row,48,"own")
        v=score_events(0,[("READY 1",2),("TOKEN 0 11 2 3",4)],req,"own")
        self.assertEqual((v["tokens"],v["stop"]),([2],"eos"))
