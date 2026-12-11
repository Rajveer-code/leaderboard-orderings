"""The grading run must not hang when a pool thread crashes (it did for five hours on 2026-12-11), and one runaway
answer must not take the machine's memory or the verdicts of its neighbours."""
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


RUNAWAY = """
import sys, threading
sys.path.insert(0, sys.argv[1])
import rb_p2_grade as R
def rec(answer):
    text = f"Final Answer: The final answer is ${answer}$. I hope it is correct."
    return {"source": "oll_v2_mathhard", "response": text, "gold": "5", "extra": {}}
if __name__ == "__main__":
    killed = []
    kill = R.psutil.Process.kill
    R.psutil.Process.kill = lambda p: (killed.append(p.pid), kill(p))
    threading.excepthook = R._end_run
    threading.Thread(target=R._cap_worker_memory, daemon=True).start()
    R.WORKER_MAX_GB = 0.5
    # the answer lemon07r/Gemma-2-Ataraxy-v4c-9B gave to precalculus/22
    nested = r"\\sqrt{2 + \\sqrt{2 + \\sqrt{2}}}"
    with R.ProcessPool(max_workers=1) as pool:
        out = R.grade_all([rec("5"), rec(nested + "^{3^{100}} - 3^{99} " + nested), rec("6"), rec("5")], "em_2024", pool)
    print(out, len(killed))
"""


def test_runaway_answer_is_stopped_alone(tmp_path):
    script = tmp_path / "run.py"
    script.write_text(RUNAWAY, encoding="utf-8")
    out = subprocess.run([sys.executable, str(script), str(SCRIPTS)], capture_output=True, text=True, timeout=400)
    verdicts, killed = out.stdout.split()[-2:]
    assert verdicts == "1-01"
    assert int(killed) >= 1  # by the memory cap, not only the timeout
