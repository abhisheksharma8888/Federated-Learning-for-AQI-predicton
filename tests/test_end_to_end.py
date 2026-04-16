import subprocess
import sys

def test_quick_run():
    cmd = [sys.executable, '-m', 'src.train', '--rounds', '1', '--clients', '4', '--clients-per-round', '2', '--sparsify-percent', '0.05']
    ret = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    assert ret.returncode == 0, f"Train script failed: {ret.stderr.decode()[:200]}"
