import unittest
import numpy as np
from harpq.micro_prefill import prefill_bill


class PrefillBillTests(unittest.TestCase):
    def test_each_ttft_pair_must_clear_threshold_no_pooling(self):
        from harpq.micro_prefill import ttft_screen
        cells={(g,k,r):(100,79) for g in (2,4) for k in ("wiki","play") for r in (0,1)}
        self.assertTrue(ttft_screen(cells));cells[2,"play",1]=(100,80);self.assertTrue(ttft_screen(cells))
        cells[2,"play",1]=(100,81);self.assertFalse(ttft_screen(cells))
        del cells[4,"wiki",0]
        with self.assertRaises(ValueError):ttft_screen(cells)

    def test_clock_crosses_both_orders_in_each_host_prompt_cell(self):
        from harpq.micro_prefill import clock_jobs
        jobs=clock_jobs();self.assertEqual(len(set(jobs)),16)
        for g in (2,4):
            for k in ("wiki","play"):
                arms=[a for _,b,a,key in jobs if (b,key)==(g,k)]
                self.assertEqual(arms[:2],arms[2:][::-1]);self.assertEqual(set(arms[:2]),{"serial","layer"})

    def test_one_actual_read_for_each_projection_not_just_a_matching_total(self):
        from harpq.micro_prefill import verified_base
        want=[["q",2,100,80],["k",3,60,50]]
        self.assertEqual(verified_base(want,["disk","disk"],want),[160,130])
        for seen,src in ((want[::-1],["disk","disk"]),(want,[ "ram","disk"]),
                         ([["q",2,160,130],["k",3,0,0]],["disk","disk"])):
            with self.assertRaises(ValueError):verified_base(seen,src,want)

    def test_prefill_reconstructs_each_positions_queue_from_actual_layer_order(self):
        from harpq.micro_prefill import position_queue
        trace=[[layer,j] for layer in range(3) for j in range(4)]
        self.assertEqual(position_queue(trace,3,4,2),[[0,2],[1,2],[2,2]])
        with self.assertRaises(ValueError):position_queue(trace[:-1],3,4,2)
        with self.assertRaises(ValueError):position_queue(trace[::-1],3,4,2)

    def test_deduplicates_per_layer_never_across_layers_and_charges_every_row(self):
        pages=np.array([[[1,2],[2,3]],[[2,3],[2,3]]],dtype=np.uint16)
        b=prefill_bill(pages,[[100,80],[60,50]],row=8,page=4)
        self.assertEqual(b["serial_file_h2d"],[208,178])
        self.assertEqual(b["once_per_layer_file_h2d"],[148,128])
        self.assertEqual(b["also_union_file_h2d"],[136,116])
        self.assertEqual(b["peak_union_pages"],3)

    def test_rejects_changed_geometry_or_invalid_page_ids(self):
        for p in (np.array([[[1,1]]]),np.array([[[-1,2]]]),np.array([[[0,3584]]])):
            with self.assertRaises(ValueError):prefill_bill(p,[[1,1]])
        with self.assertRaises(ValueError):prefill_bill(np.zeros((2,1,1),dtype=int),[[1,1]])
