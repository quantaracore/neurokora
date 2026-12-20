"""Console output must survive a Windows cp1252 console (Python 3.12 does not use UTF-8 mode there).

`convert(verbose=True)` used to raise UnicodeEncodeError when stdout could not encode an arrow. These tests run it in a subprocess whose stdout is
forced to cp1252, and keep print() text and the machine-parsed markers of the generated scripts honest. stdout is never reconfigured by the package.
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

import neurocuda

PKG = Path(neurocuda.__file__).resolve().parent
EXAMPLES = PKG.parent / "examples"

CODE = """
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import neurocuda as nc
torch.manual_seed(0)
ann = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
x, y = torch.rand(128, 1, 8, 8), torch.randint(0, 4, (128,))
snn, stats = nc.convert(ann, DataLoader(TensorDataset(x, y), batch_size=64), qcfs_epochs=1, if_epochs=1, verbose=True)
print("done", type(snn).__name__)
"""


def _cp1252_unsafe(text):
    bad = set()
    for ch in text:
        try:
            ch.encode("cp1252")
        except UnicodeEncodeError:
            bad.add(ch)
    return bad


def test_convert_verbose_runs_on_a_cp1252_console():
    env = dict(os.environ, PYTHONIOENCODING="cp1252", CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONUTF8", None)
    r = subprocess.run([sys.executable, "-c", CODE], capture_output=True, env=env, timeout=300)
    err = r.stderr.decode("cp1252", "replace")
    assert r.returncode == 0, err[-800:]
    assert "UnicodeEncodeError" not in err
    assert b"done" in r.stdout


def _print_texts(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    yield node.lineno, sub.value


def test_no_print_text_outside_cp1252_in_the_package_and_examples():
    offenders = []
    files = sorted(PKG.rglob("*.py")) + (sorted(EXAMPLES.glob("*.py")) if EXAMPLES.is_dir() else [])
    for path in files:
        for line, text in _print_texts(path):
            bad = _cp1252_unsafe(text)
            if bad:
                offenders.append(f"{path.name}:{line} {sorted(hex(ord(c)) for c in bad)}")
    assert offenders == []


@pytest.mark.parametrize("file,marker", [("backends/spinnaker.py", "NEUROCUDA_SPINNAKER_SUCCESS"), ("backends/brainscales.py", "NEUROCUDA_BSS2_SUCCESS")])
def test_generated_script_markers_are_unchanged(file, marker):
    assert marker in (PKG / file).read_text(encoding="utf-8")


def test_the_package_does_not_reconfigure_stdout():
    for path in PKG.rglob("*.py"):
        assert "reconfigure(" not in path.read_text(encoding="utf-8"), path
