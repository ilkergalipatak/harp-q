import hashlib
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
from granite_native_period import feed_history, workload
from granite_self_feed import verify_choices


class SelfFeedTests(unittest.TestCase):
    def test_64_pilot_only_accepts_two_short_prompts(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"ids"
            for pairs,prompt,width,valid in ((1,True,16,True),(5,True,16,False),(1,False,64,False),(1,True,64,False)):
                data=(("1 "*width).strip()+"\n").encode()*(2*pairs);p.write_bytes(data)
                args=(p,hashlib.sha256(data).hexdigest(),pairs)
                if valid:self.assertEqual(workload(*args,positions=64,prompt_only=prompt),data)
                else:
                    with self.assertRaises(ValueError):workload(*args,positions=64,prompt_only=prompt)

    def test_prompt_mount_has_no_continuations(self):
        with TemporaryDirectory() as tmp:
            p=Path(tmp)/"prompts.txt"
            for width in (15,16,17,32):
                raw=(("1 "*width).strip()+"\n").encode()*10;p.write_bytes(raw)
                args=p,hashlib.sha256(raw).hexdigest(),5
                if width==16:self.assertEqual(workload(*args,positions=32,prompt_only=True),raw)
                else:
                    with self.assertRaises(ValueError):workload(*args,positions=32,prompt_only=True)

    def test_feed_chain_requires_previous_native_argmax_even_at_request_boundary(self):
        data=b"3 4\n1 2\n"
        log=["GNFEED 0 0 3 0","GNFEED 0 1 4 2","GNFEED 0 2 2 1","GNFEED 0 3 1 0",
             "GNFEED 1 0 1 4","GNFEED 1 1 2 3","GNFEED 1 2 3 1","GNFEED 1 3 1 2"]
        full,next_ids=feed_history(data,log,4,5)
        self.assertEqual(full,b"3 4 2 1\n1 2 3 1\n")
        scores=np.eye(5)[next_ids]
        verify_choices(scores,next_ids)
        tie=scores.copy();tie[0,1,0]=1
        with self.assertRaises(ValueError):verify_choices(tie,next_ids)
        bad=scores.copy();bad[1,1,0]=np.nan
        with self.assertRaises(ValueError):verify_choices(bad,next_ids)
        for at,row in ((2,"GNFEED 0 2 1 1"),(4,"GNFEED 1 0 0 4"),(6,"GNFEED 0 2 3 1"),(7,"GNFEED 1 3 1 5")):
            with self.assertRaises(ValueError):feed_history(data,[*log[:at],row,*log[at+1:]],4,5)
        with self.assertRaises(ValueError):feed_history(data,log[:-1],4,5)
        with self.assertRaises(ValueError):feed_history(data,[*log,log[-1]],4,5)

    @unittest.skipUnless(shutil.which("c++"),"C++17 compiler unavailable for native greedy primitive")
    def test_native_first_argmax_and_nonfinite_rejection(self):
        with TemporaryDirectory() as tmp:
            exe=Path(tmp)/"check"
            src=b'''#include "granite_greedy.hpp"
#include <limits>
int main(){float a[]={-3,-1,-1,-2};
 if(gn::greedy_id(a,4)!=1)return 1;
 a[3]=std::numeric_limits<float>::infinity();
 try {gn::greedy_id(a,4);} catch(const std::exception&) {return 0;} return 2;}
'''
            subprocess.run(["c++","-std=c++17","-I",str(ROOT/"native/src"),"-x","c++","-","-o",exe],
                           input=src,check=True)
            subprocess.run([exe],check=True)
