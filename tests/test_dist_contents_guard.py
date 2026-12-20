"""
Tests for scripts/ci/check_dist_contents.py: positive cases (a clean sdist and wheel pass) and negative cases
(each denylist entry and the wheel top-level rule fire). The archives are tiny files built in a temporary folder.
"""
import importlib.util
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ci" / "check_dist_contents.py"
spec = importlib.util.spec_from_file_location("check_dist_contents", SCRIPT)
guard = importlib.util.module_from_spec(spec)
sys.modules["check_dist_contents"] = guard
spec.loader.exec_module(guard)


def make_sdist(tmp_path, names, root="pkg-1.0"):
    p = tmp_path / "pkg-1.0.tar.gz"
    with tarfile.open(p, "w:gz") as t:
        for n in names:
            data = b"x"
            ti = tarfile.TarInfo(f"{root}/{n}")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return str(p)


def make_wheel(tmp_path, names):
    p = tmp_path / "pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(p, "w") as z:
        for n in names:
            z.writestr(n, "x")
    return str(p)


CLEAN_SDIST = ["README.md", "LICENSE", "NOTICE", "pyproject.toml", "requirements.txt", "neurokora/__init__.py", "neurokora/compiler.py"]
CLEAN_WHEEL = ["neurokora/__init__.py", "neurokora/compiler.py", "pkg-1.0.dist-info/METADATA", "pkg-1.0.dist-info/licenses/LICENSE"]


def test_clean_sdist_and_wheel_pass(tmp_path, capsys):
    s, w = make_sdist(tmp_path, CLEAN_SDIST), make_wheel(tmp_path, CLEAN_WHEEL)
    assert guard.main([s, w, "--require", "LICENSE", "NOTICE"]) == 0
    assert "clean" in capsys.readouterr().out


@pytest.mark.parametrize("bad", [
    "CLAUDE.md", "STRATEGY.md", "Krishnav1_README.md", "results/LEDGER.md", "scripts/experiments/x.py", "tests/test_x.py",
    "docs/EVIDENCE_STATUS.md", "examples/demo.py", "assets/logo.png", "weights/model.npz", "notes/SEED0_MOBILE.md",
    "notes/job_ACCEPTANCE.md", "docs/INRC_x.md", "cfg/.env", "keys/server.pem", ".github/workflows/ci.yml",
    "data/run.sqlite3", "neurokora/net.pt",
])
def test_each_denylist_entry_fires_in_an_sdist(tmp_path, capsys, bad):
    s = make_sdist(tmp_path, CLEAN_SDIST + [bad])
    assert guard.main([s]) == 1
    assert bad in capsys.readouterr().out


def test_wheel_with_extra_top_level_entry_fails(tmp_path, capsys):
    w = make_wheel(tmp_path, CLEAN_WHEEL + ["models/__init__.py"])
    assert guard.main([w]) == 1
    assert "unexpected top-level entries" in capsys.readouterr().out


def test_required_file_missing_from_sdist_fails(tmp_path, capsys):
    s = make_sdist(tmp_path, [n for n in CLEAN_SDIST if n != "NOTICE"])
    assert guard.main([s, "--require", "LICENSE", "NOTICE"]) == 1
    assert "required file missing" in capsys.readouterr().out


def test_unsupported_archive_is_an_error(tmp_path):
    p = tmp_path / "a.rar"
    p.write_bytes(b"x")
    assert guard.main([str(p)]) == 2


def test_missing_archive_is_an_error(tmp_path):
    assert guard.main([str(tmp_path / "nope.whl")]) == 2


def test_wheel_with_both_import_names_is_rejected_by_default(tmp_path, capsys):
    # Architecture B: the neurokora distribution must never ship a neurocuda/ directory (that directory belongs to the legacy distribution).
    w = make_wheel(tmp_path, CLEAN_WHEEL + ["neurocuda/__init__.py"])
    assert guard.main([w]) == 1
    assert "['neurocuda']" in capsys.readouterr().out


def test_legacy_wheel_is_checked_with_its_own_package_name(tmp_path, capsys):
    w = make_wheel(tmp_path, ["neurocuda/__init__.py", "pkg-1.0.dist-info/METADATA", "pkg-1.0.dist-info/licenses/LICENSE"])
    assert guard.main([w, "--package", "neurocuda"]) == 0
    assert guard.main([w]) == 1          # the default package is neurokora
    assert "['neurocuda']" in capsys.readouterr().out


def test_wheel_with_only_dist_info_passes(tmp_path):
    w = make_wheel(tmp_path, ["pkg-1.0.dist-info/METADATA", "pkg-1.0.dist-info/licenses/LICENSE"])
    assert guard.main([w]) == 0
