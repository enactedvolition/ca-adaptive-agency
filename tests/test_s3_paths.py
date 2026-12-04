"""Step 3 path-only overrides: with the env vars unset, exp17_evo / exp19_run read and write exactly the old directories."""
import os, subprocess, sys
MVP = os.path.join(os.path.dirname(__file__), "..", "mvp")
def _run(code, env_extra=None):
    env = {k: v for k, v in os.environ.items() if k not in ("EXP17_OUT", "EXP19_FORK", "EXP16_OUT")}
    env.update(env_extra or {}); env["JAX_PLATFORMS"] = "cpu"
    return subprocess.run([sys.executable, "-c", code], cwd=MVP, env=env, capture_output=True, text=True, check=True).stdout.strip()
def test_exp17_out_default_and_override():
    code = "import os, exp17_evo as E; print(os.path.abspath(E.E16.OUT))"
    assert _run(code) == os.path.abspath(os.path.join(MVP, "runs17"))
    assert _run(code, {"EXP17_OUT": "/tmp/x17"}) == "/tmp/x17"
def test_exp19_fork_default_and_override():
    code = "import os, exp19_run as E; print(os.path.abspath(E.FORK))"
    assert _run(code) == os.path.abspath(os.path.join(MVP, "runs17"))
    assert _run(code, {"EXP19_FORK": "/tmp/f19"}) == "/tmp/f19"
