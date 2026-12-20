"""Tests for scripts/ci/scan_credentials.py. Fake secrets are assembled at run time; none is a real credential."""
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

CI = Path(__file__).resolve().parents[1] / "scripts" / "ci"
spec = importlib.util.spec_from_file_location("scan_credentials", CI / "scan_credentials.py")
sc = importlib.util.module_from_spec(spec)
sys.modules["scan_credentials"] = sc
spec.loader.exec_module(sc)

FAKES = {
    "private-key-block": "-----BEGIN " + "RSA PRIVATE KEY-----",
    "aws-access-key-id": "AKIA" + "ABCDEFGHIJKLMNOP",
    "github-token": "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8",
    "huggingface-token": "hf_" + "abcdefghijklmnopqrstuvwxyzABCD",
    "slack-token": "xoxb-" + "1234567890-abcdefghij",
    "google-api-key": "AIza" + "SyA1B2C3D4E5F6G7H8I9J0K1L2M3N4O5P6Q",
    "llm-provider-key": "sk-" + "abcdefghijklmnopqrstuvwxyz0123456789",
    "json-web-token": "eyJ" + "hbGciOiJIUzI1NiJ9." + "eyJzdWIiOiIxMjM0NTY3ODkwIn0." + "dBjftJeZ4CVPmB92K27uhbUJU1p1r",
    "url-with-password": "https://" + "user:hunter2hunter2@" + "example.invalid/x",
    "assigned-secret": 'api_key = "' + "abcd1234efgh5678" + '"',
}


def run(*args):
    return sc.main([str(a) for a in args])


@pytest.mark.parametrize("rule", sorted(FAKES))
def test_each_rule_fires_and_never_prints_the_secret(rule, tmp_path, capsys):
    (tmp_path / "f.txt").write_text(f"x = 1\n# {FAKES[rule]}\n", encoding="utf-8")
    assert run("--root", tmp_path) == 1
    out = capsys.readouterr().out
    assert rule in out and "f.txt:2" in out
    assert FAKES[rule] not in out and FAKES[rule].split()[-1] not in out


def test_clean_tree_and_placeholders_pass(tmp_path):
    (tmp_path / "a.py").write_text('token = "${{ secrets.NAME }}"\npassword = os.environ["X"]\napi_key = "<your key>"\n', encoding="utf-8")
    (tmp_path / "b.bin").write_bytes(b"\0" + FAKES["aws-access-key-id"].encode())     # binary content is skipped
    assert run("--root", tmp_path) == 0


def test_usage_errors(tmp_path):
    assert run() == 2
    assert run("--root", tmp_path / "missing") == 2


def _git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                          check=True, capture_output=True, text=True).stdout.strip()


def test_history_scan_finds_a_secret_that_was_deleted_later(tmp_path, capsys):
    _git(tmp_path, "init", "-q")
    (tmp_path / "a.txt").write_text("clean\n")
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "c1")
    base = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "a.txt").write_text(FAKES["github-token"] + "\n")
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "adds a secret")
    (tmp_path / "a.txt").write_text("clean again\n")
    _git(tmp_path, "add", "."); _git(tmp_path, "commit", "-qm", "removes it")
    assert run("--repo", tmp_path, "--rev", "HEAD") == 0                       # tip tree is clean
    assert run("--repo", tmp_path, "--history", "HEAD") == 1                   # history is not
    assert run("--repo", tmp_path, "--history", f"HEAD --not {base}") == 1     # a range that contains the secret commit
    capsys.readouterr()
    assert run("--repo", tmp_path, "--history", base) == 0                     # a range before it
