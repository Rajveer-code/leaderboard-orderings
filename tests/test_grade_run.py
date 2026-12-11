"""The grading run must end, not hang, when a pool thread crashes (it hung for five hours on 2026-12-11)."""
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CODE = """
import sys, time
sys.path.insert(0, sys.argv[1])
import rb_p2_grade as R
import pebble.pool.process as P
def slow_to_die(process):
    raise RuntimeError("Unable to terminate PID 0")
if __name__ == "__main__":
    assert P.stop_process.__globals__["CONSTS"].term_timeout == 60
    P.stop_process = slow_to_die
    R.threading.excepthook = R._end_run
    pool = R.ProcessPool(max_workers=1)
    pool.schedule(time.sleep, args=(600,), timeout=1).result()
"""


def test_crashed_pool_thread_ends_the_run(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(CODE, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script), str(SCRIPTS)], capture_output=True, text=True, timeout=120)
    assert out.returncode == 1
    assert "Unable to terminate PID" in out.stderr
