"""MLIPmd and MLIPliquid pass -device= to the calculator, and leave MLIPmd.py unchanged without it.

Runs the csh scripts with -nr (no MD), so it needs csh and bc but no MLIP.
"""
import ast
import os
import shutil
import subprocess
from pathlib import Path

import pytest

BIN = Path(__file__).resolve().parents[1] / "bin"
POSCAR = "Al1 Ti1\n1.0\n3 0 0\n0 3 0\n0 0 3\nAl Ti\n1 1\nDirect\n0 0 0\n0.5 0.5 0.5\n"

# MLIPmd.py exactly as PhaseForge 4f88f0d writes it for these arguments.
UPSTREAM = '''import numpy as np
from pymatgen.core import Structure

from materialsframework.calculators import ORBCalculator

structure = Structure.from_file("POSCAR")

calculator = ORBCalculator(
    model="orb-v3",
    ensemble="nvt_nose_hoover",
    timestep=1.0,
    temperature=1500,
    logfile='-',
)

res = calculator.run(structure=structure, steps=2000)

res["final_structure"].to("CONTCAR", fmt="poscar")
np.savetxt('total_energy_nvt.txt', res["total_energy"])
np.savetxt('energy', [np.mean(res["total_energy"])], fmt="%.8f")
'''

pytestmark = pytest.mark.skipif(shutil.which("csh") is None or shutil.which("bc") is None,
                                reason="needs csh and bc")


def run(cmd, cwd):
    env = dict(os.environ, PATH=f"{BIN}:{os.environ['PATH']}")
    subprocess.run(cmd, cwd=cwd, env=env, check=True, capture_output=True)
    return (cwd / "MLIPmd.py").read_text()


def calculator_kwargs(src):
    call = next(n for n in ast.walk(ast.parse(src))
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "ORBCalculator")
    return {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def test_no_flag_is_unchanged(tmp_path):
    src = run(["csh", "-f", str(BIN / "MLIPmd"), "-mlip=ORB", "-model=orb-v3", "-temp=1500", "-nr"], tmp_path)
    assert src == UPSTREAM


def test_md_device(tmp_path):
    src = run(["csh", "-f", str(BIN / "MLIPmd"), "-mlip=ORB", "-model=orb-v3", "-temp=1500",
               "-device=cuda", "-nr"], tmp_path)
    assert calculator_kwargs(src)["device"] == "cuda"


def test_liquid_passes_device(tmp_path):
    (tmp_path / "POSCAR").write_text(POSCAR)
    (tmp_path / "atomlabel.tmp").write_text("Al\nTi\n")
    src = run(["csh", "-f", str(BIN / "MLIPliquid"), "-mlip=ORB", "-model=orb-v3", "-dt=50",
               "-device=cuda", "-nr"], tmp_path)
    kw = calculator_kwargs(src)
    assert kw["device"] == "cuda"
    assert kw["temperature"] == pytest.approx((933.47 + 1941) / 2 + 50)
