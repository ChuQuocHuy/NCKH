"""CPU wait policy is applied before native AI runtimes are loaded."""
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest


class CpuWaitPolicyTests(unittest.TestCase):
    def test_setup_overrides_active_wait_without_loading_ai(self):
        code_dir = Path(__file__).resolve().parents[2] / '01_code'
        env = os.environ.copy()
        env.update(PYTHONPATH=str(code_dir), OMP_WAIT_POLICY='ACTIVE',
                   KMP_BLOCKTIME='200', OMP_NUM_THREADS='1')
        code = (
            "import os,sys,json; from core.runtime import setup; "
            "setup(); setup(); "
            "print(json.dumps({'wait':os.environ['OMP_WAIT_POLICY'],"
            "'block':os.environ['KMP_BLOCKTIME'],'threads':os.environ['OMP_NUM_THREADS'],"
            "'heavy':[m for m in ('torch','numpy','cv2','ultralytics') if m in sys.modules]}))"
        )
        result = subprocess.run([sys.executable, '-B', '-c', code], env=env,
                                capture_output=True, text=True, timeout=30, check=True)
        observed = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(observed, {'wait':'PASSIVE', 'block':'0', 'threads':'1', 'heavy':[]})
