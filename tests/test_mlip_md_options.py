"""-steps, -skip and -seed reach MLIPmd.py, directly and through MLIPliquid. Runs the csh scripts with -nr."""
import ast
import os
import shutil
import subprocess
from pathlib import Path

import pytest

BIN = Path(__file__).resolve().parents[1] / "bin"

pytestmark = pytest.mark.skipif(shutil.which("csh") is None or shutil.which("bc") is None,
                                reason="needs csh and bc")


def run(cmd, cwd):
    env = dict(os.environ, PATH=f"{BIN}:{os.environ['PATH']}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True)
    return (cwd / "MLIPmd.py").read_text()


def check(src, steps, skip, seed):
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    run_call = next(c for c in calls if getattr(c.func, "attr", "") == "run")
    assert ast.literal_eval(next(k.value for k in run_call.keywords if k.arg == "steps")) == steps
    seeds = [c for c in calls if getattr(c.func, "attr", "") == "seed"]
    assert [ast.literal_eval(c.args[0]) for c in seeds] == ([seed] if seed is not None else [])
    savetxt = [c for c in calls if getattr(c.func, "attr", "") == "savetxt" and ast.literal_eval(c.args[0]) == "energy"]
    mean_arg = savetxt[0].args[1].elts[0].args[0]
    if skip is None:
        assert isinstance(mean_arg, ast.Subscript) and isinstance(mean_arg.slice, ast.Constant)
    else:
        assert isinstance(mean_arg.slice, ast.Slice) and ast.literal_eval(mean_arg.slice.lower) == skip


def test_md_options(tmp_path):
    src = run(["csh", "-f", str(BIN / "MLIPmd"), "-mlip=ORB", "-model=x", "-temp=1500",
               "-steps=6000", "-skip=1000", "-seed=7", "-nr"], tmp_path)
    check(src, 6000, 1000, 7)


def test_md_defaults(tmp_path):
    src = run(["csh", "-f", str(BIN / "MLIPmd"), "-mlip=ORB", "-model=x", "-temp=1500", "-nr"], tmp_path)
    check(src, 2000, None, None)


def test_liquid_passes_options(tmp_path):
    (tmp_path / "atomlabel.tmp").write_text("C\n")
    src = run(["csh", "-f", str(BIN / "MLIPliquid"), "-mlip=ORB", "-model=x", "-dt=50",
               "-device=cuda", "-steps=300", "-skip=100", "-seed=3", "-nr"], tmp_path)
    check(src, 300, 100, 3)
    assert "device='cuda'" in src
