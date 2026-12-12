"""The csh scripts end with a newline, so tcsh finds the last endif when it skips an else branch.

Without it MLIPmd and MLIPliquid exit 1 ("else: endif not found.") after every MD run, and ternary_search stops.
Runs the real (non -nr) branch with stub MLIPmd and python on PATH.
"""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

BIN = Path(__file__).resolve().parents[1] / "bin"

pytestmark = pytest.mark.skipif(shutil.which("csh") is None or shutil.which("bc") is None,
                                reason="needs csh and bc")


@pytest.fixture
def stubs(tmp_path):
    d = tmp_path / "stubs"
    d.mkdir()
    for name in ("MLIPmd", "python"):
        (d / name).write_text("#!/bin/sh\nexit 0\n")
        (d / name).chmod(0o755)
    return d


def test_every_script_ends_with_newline():
    for f in BIN.iterdir():
        if f.is_file():
            assert f.read_bytes().endswith(b"\n"), f.name


def run(script, args, cwd, path):
    env = dict(os.environ, PATH=f"{path}:{os.environ['PATH']}")
    return subprocess.run(["csh", "-f", str(BIN / script), *args], cwd=cwd, env=env, capture_output=True, text=True)


def test_liquid_run_branch_exits_zero(tmp_path, stubs):
    (tmp_path / "atomlabel.tmp").write_text("Al\nTi\n")
    r = run("MLIPliquid", ["-mlip=ORB", "-model=x", "-dt=50"], tmp_path, stubs)
    assert r.returncode == 0, r.stderr + r.stdout


def test_md_run_branch_exits_zero(tmp_path, stubs):
    r = run("MLIPmd", ["-mlip=ORB", "-model=x", "-temp=1500"], tmp_path, stubs)
    assert r.returncode == 0, r.stderr + r.stdout
