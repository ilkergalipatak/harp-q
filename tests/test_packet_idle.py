from pathlib import Path
import subprocess
import tempfile
import unittest


class PacketIdle(unittest.TestCase):
    def probe(self, samples):
        src=Path(__file__).resolve().parents[1]/'scripts/packet_idle.sh'
        with tempfile.TemporaryDirectory() as work:
            cmd='source "$1" || exit 2; shift; expected=$1; shift; i=0; probe() { head -1 samples; tail -n +2 samples > next; mv next samples; }; wait_packet_idle "$expected" 2 0 probe'
            Path(work,'samples').write_text('\n'.join(samples)+'\n')
            r=subprocess.run(['bash','-c',cmd,'test',str(src),'GPU-0'],cwd=work,capture_output=True)
            out=Path(work,'idle.txt')
            return r.returncode,out.read_text().strip() if out.exists() else None

    def test_transient_utilization_must_reach_zero_before_start(self):
        self.assertEqual(self.probe(['GPU-0, 0, 1','GPU-0, 0, 0']),(0,'GPU-0, 0, 0'))

    def test_busy_or_wrong_identity_is_never_admitted(self):
        for sample in ('GPU-1, 0, 0','GPU-0, 12, 0','GPU-0, 0, 1'):
            rc,line=self.probe([sample,sample])
            self.assertNotEqual(rc,0);self.assertIsNone(line)
