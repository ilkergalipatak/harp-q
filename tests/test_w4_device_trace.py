import sqlite3
import unittest
from pathlib import Path
import sys
import tempfile
from harpq.w4_device_trace import interval, verdict
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from audit_resident_w4 import shape


class W4TraceTests(unittest.TestCase):
    def setUp(self):
        self.db=sqlite3.connect(':memory:');self.addCleanup(self.db.close)
        self.db.executescript('''
            CREATE TABLE StringIds(id INTEGER,value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,demangledName INTEGER,deviceId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start INTEGER,end INTEGER);
            INSERT INTO StringIds VALUES (1,'void mul_mat_vec_q<ggml_type>(...)'),(2,'quantize_q8_1'),(3,'ProgressiveGemvKernel');
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10,15,2,0),(16,24,1,0),(30,35,2,0),(36,45,1,0);
        ''')

    def test_counts_only_real_device_work_and_keeps_activation_separate(self):
        self.assertEqual(interval(self.db,5,50,1,2),dict(multiply=17,total=27))
        with self.assertRaises(ValueError):interval(self.db,5,50,0,2)
        with self.assertRaises(ValueError):interval(self.db,5,40,1,2)
        self.db.execute('INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (6,7)')
        with self.assertRaises(ValueError):interval(self.db,5,50,1,2)

    def test_wide4_requires_the_expected_dispatch_and_geometry_in_every_multiply(self):
        self.db.executescript("""delete from CUPTI_ACTIVITY_KIND_KERNEL;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column gridX integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column gridY integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column gridZ integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column blockX integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column blockY integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column blockZ integer;
          alter table CUPTI_ACTIVITY_KIND_KERNEL add column shortName integer;
          insert into StringIds values(4,'void harp::WideResidentW4Kernel(float const*, ...)');
          insert into StringIds values(5,'WideResidentW4Kernel');
          insert into CUPTI_ACTIVITY_KIND_KERNEL values(10,15,4,0,1024,1,1,256,1,1,5);
          insert into CUPTI_ACTIVITY_KIND_KERNEL values(16,22,4,0,1024,1,1,256,1,1,5);""")
        self.assertEqual(interval(self.db,5,24,0,2,wide_rows=4096),dict(multiply=11,total=11))
        with self.assertRaises(ValueError):
            interval(self.db,5,24,0,2,wide_rows=4096,lane_table=True)
        self.db.execute("update StringIds set value='TableResidentW4Kernel' where id=5")
        self.assertEqual(interval(self.db,5,24,0,2,wide_rows=4096,lane_table=True),dict(multiply=11,total=11))
        with self.assertRaises(ValueError):interval(self.db,5,24,0,2,wide_rows=4096)
        self.db.execute("update StringIds set value='WideResidentW4Kernel' where id=5")
        with self.assertRaises(ValueError):interval(self.db,5,24,0,2)
        for changes in ('gridX=128','blockX=64','shortName=3'):
            self.db.execute('savepoint original')
            self.db.execute(f'update CUPTI_ACTIVITY_KIND_KERNEL set {changes} where start=16')
            with self.assertRaises(ValueError):interval(self.db,5,24,0,2,wide_rows=4096)
            self.db.execute('rollback to original');self.db.execute('release original')

    def test_one_bad_pair_or_unmatched_clocks_cannot_pass(self):
        self.assertEqual(verdict([.85]*6,[True]*6),'pass')
        self.assertEqual(verdict([.86]*5+[.84],[True]*6),'below')
        self.assertEqual(verdict([1.]*6,[True]*5+[False]),'inconclusive-clocks')
        with self.assertRaises(ValueError):verdict([.99],[True])

    def test_full_sqlite_export_uses_faster_multiply_not_all_kernels(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp);db=sqlite3.connect(d/'trace.sqlite')
            db.executescript('''create table NVTX_EVENTS(start,end,text,textId);
                create table StringIds(id integer primary key,value);
                create table CUPTI_ACTIVITY_KIND_KERNEL(start,end,demangledName,deviceId);
                insert into StringIds values(1,'ProgressiveGemvKernel'),(2,'mul_mat_vec_q'),(3,'quantize_q8_1');''')
            n=4096**2
            log=[f'geometry 4096 4096 32 75497472 {n//2+n//32} {18*n//32} {20*n//32}']
            stamp=0
            for rep,order in enumerate(((0,1,2),(1,2,0),(2,0,1),(2,1,0),(1,0,2),(0,2,1))):
                for mode in (rep%2,1-rep%2):
                    for arm in order:
                        start=stamp;label=f'w4/{rep}/{mode}/{arm}';kernels=[]
                        for _ in range(256):
                            if arm:kernels.append((stamp,stamp+4,3,0));stamp+=4
                            end=stamp+(100,86,90)[arm];kernels.append((stamp,end,2 if arm else 1,0));stamp=end
                        db.executemany('insert into CUPTI_ACTIVITY_KIND_KERNEL values(?,?,?,?)',kernels)
                        db.execute('insert into NVTX_EVENTS values(?,?,?,NULL)',(start,stamp,label))
                        post=2700 if (rep,mode,arm)==(1,1,2) else 2715
                        log.append(f'{label} {stamp-start+100} 2715 10000 {post} 10000');stamp+=1000
            db.commit();db.close();log.append('all_bank_outputs_exact')
            for f in ('plain.log','trace.log'):(d/f).write_text('\n'.join(log))
            result=shape(d,4096,4096)['result']
            self.assertEqual(result['hot']['observed_verdict'],'pass')
            self.assertEqual(result['rotating']['observed_verdict'],'inconclusive-clocks')
            self.assertEqual(result['hot']['multiply_ratios'],[.86]*6)
            self.assertEqual(result['hot']['all_device_ratios'],[.90]*6)
