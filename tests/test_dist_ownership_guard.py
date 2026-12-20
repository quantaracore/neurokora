"""scripts/ci/check_dist_ownership.py: two wheels must not claim the same installed file."""
import importlib.util
import pathlib
import zipfile

SPEC = importlib.util.spec_from_file_location("check_dist_ownership", pathlib.Path(__file__).resolve().parents[1] / "scripts" / "ci" / "check_dist_ownership.py")
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def wheel(tmp_path, dist, files):
    path = tmp_path / f"{dist}-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as z:
        rows = []
        for f in files + [f"{dist}-1.0.dist-info/METADATA"]:
            z.writestr(f, "x")
            rows.append(f"{f},,")
        z.writestr(f"{dist}-1.0.dist-info/RECORD", "\n".join(rows) + f"\n{dist}-1.0.dist-info/RECORD,,\n")
    return str(path)


def test_disjoint_wheels_pass(tmp_path):
    a = wheel(tmp_path, "neurokora", ["neurokora/__init__.py", "neurokora/models.py"])
    b = wheel(tmp_path, "neurocuda", ["neurocuda/__init__.py"])
    assert guard.main([a, b, "--expect", "neurokora=neurokora", "--expect", "neurocuda=neurocuda"]) == 0


def test_a_shared_file_is_reported(tmp_path, capsys):
    a = wheel(tmp_path, "neurokora", ["neurokora/__init__.py", "neurocuda/__init__.py"])
    b = wheel(tmp_path, "neurocuda", ["neurocuda/__init__.py"])
    assert guard.main([a, b]) == 1
    assert "neurocuda/__init__.py is claimed by ['neurocuda', 'neurokora']" in capsys.readouterr().out


def test_files_outside_the_expected_package_are_reported(tmp_path, capsys):
    a = wheel(tmp_path, "neurokora", ["neurokora/__init__.py", "models.py"])
    assert guard.main([a, "--expect", "neurokora=neurokora"]) == 1
    assert "outside neurokora/" in capsys.readouterr().out


def test_bad_archive_is_an_error(tmp_path):
    bad = tmp_path / "x.whl"
    bad.write_bytes(b"not a zip")
    assert guard.main([str(bad)]) == 2
