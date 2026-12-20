"""
Tests for scripts/ci/check_public_tree.py (public-tree privacy guard).

Every sensitive-looking string below is assembled from fragments at run time, so that this file itself passes
the guard it tests. No credential-shaped strings are used: the guard has no credential rules (GitHub secret
scanning covers those). Positive cases (clean input passes), negative cases (each rule fires), history cases
(content deleted in a later commit is still found; a baseline accepts what is already public).
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "ci" / "check_public_tree.py"
spec = importlib.util.spec_from_file_location("check_public_tree", SCRIPT)
guard = importlib.util.module_from_spec(spec)
sys.modules["check_public_tree"] = guard
spec.loader.exec_module(guard)

# ---- fragments assembled at run time (never written contiguously in this source file)
IP = ".".join(["10", "11", "200", "7"])
JOB = "job " + "42" + "9999"
DRIVE = "nc02b" + "_mlp_seed" + "9_" + "0123456789ab"
OLD_ADDR = "someone" + "@" + "neurocuda" + ".dev"
WEBMAIL = "someone" + "@" + "gmail" + ".com"
HOME = "/" + "home" + "/" + "realperson" + "/project"
WINHOME = "C:" + "\\" + "Users" + "\\" + "realperson" + "\\" + "x"


def run(args):
    return guard.main(args)


def write(root, rel, text):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------------------- positive cases
def test_clean_tree_passes(tmp_path, capsys):
    write(tmp_path, "README.md", "A toolkit.\nExample: /home/alice/x and C:" + "\\" + "Users" + "\\" + "bob" + "\\y are placeholders.\n"
          "Documentation range address 192.0.2.1 is fine; version 1.2.3.4 is fine; job" + "s are queued.\n")
    write(tmp_path, "src/a.py", "x = 1\n")
    assert run(["--root", str(tmp_path)]) == 0
    assert "clean" in capsys.readouterr().out


def test_binary_files_are_skipped(tmp_path):
    (tmp_path / "blob.bin").write_bytes(b"\x00\x01" + IP.encode() + b"\x00")
    assert run(["--root", str(tmp_path)]) == 0


def test_placeholder_home_names_are_accepted(tmp_path):
    write(tmp_path, "d.md", "/home/user/x /Users/alice/y /home/runner/work\n")
    assert run(["--root", str(tmp_path)]) == 0


def test_allow_email_option(tmp_path):
    write(tmp_path, "c.md", f"contact {WEBMAIL}\n")
    assert run(["--root", str(tmp_path)]) == 1
    assert run(["--root", str(tmp_path), "--allow-email", WEBMAIL]) == 0


# ---------------------------------------------------------------------------- negative cases (each rule fires)
@pytest.mark.parametrize("rule,text", [
    ("internal-service-address", f"board at {IP} responded"),
    ("hardware-job-id", f"accepted {JOB}"),
    ("hardware-job-id", "Job #" + "42" + "8888 finished"),
    ("private-drive-folder", f"folder {DRIVE}"),
    ("old-brand-address", f"mail {OLD_ADDR}"),
    ("personal-webmail", f"mail {WEBMAIL}"),
    ("home-directory-path", f"cd {HOME}"),
    ("home-directory-path", f"File {WINHOME}"),
])
def test_each_rule_fires(tmp_path, capsys, rule, text):
    write(tmp_path, "docs/x.md", "line one\n" + text + "\n")
    assert run(["--root", str(tmp_path), "--json", str(tmp_path / "out.json")]) == 1
    out = capsys.readouterr().out
    assert rule in out and "docs/x.md:2" in out
    data = json.loads((tmp_path / "out.json").read_text())
    assert all("_text" not in f and IP not in json.dumps(f) for f in data["findings"])


def test_matched_text_is_hidden_unless_requested(tmp_path, capsys):
    write(tmp_path, "a.md", f"x {IP}\n")
    run(["--root", str(tmp_path)])
    assert IP not in capsys.readouterr().out
    run(["--root", str(tmp_path), "--show-matches"])
    assert IP in capsys.readouterr().out


def test_private_only_path_builtin_and_manifest(tmp_path, capsys):
    write(tmp_path, "CLAUDE.md", "rules\n")
    write(tmp_path, "notes/SEED0_MOBILE.md", "steps\n")
    write(tmp_path, "keep/ok.md", "fine\n")
    write(tmp_path, "internal/plan.md", "fine text\n")
    man = write(tmp_path / "_m", "manifest.json", json.dumps({"private_only_globs": ["internal/*"]}))
    assert run(["--root", str(tmp_path), "--manifest", str(man)]) == 1
    out = capsys.readouterr().out
    assert "CLAUDE.md" in out and "SEED0_MOBILE.md" in out and "internal/plan.md" in out and "keep/ok.md" not in out


def test_extra_denylist_file(tmp_path, capsys):
    deny = write(tmp_path / "_p", "deny.txt", "# private list\nsecret-project-codename\n")
    write(tmp_path, "a.md", "we call it Secret-Project-Codename internally\n")
    assert run(["--root", str(tmp_path), "--extra-denylist", str(deny)]) == 1
    assert "private-list:2" in capsys.readouterr().out


def test_usage_errors_return_2():
    with pytest.raises(SystemExit) as e:
        run([])
    assert e.value.code == 2


# ---------------------------------------------------------------------------- git tree and history modes
def git(repo, *a):
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                   check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "r"
    r.mkdir()
    git(r, "init", "-q")
    return r


def test_git_tree_mode(repo, capsys):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "c1")
    assert run(["--repo", str(repo), "--rev", "HEAD"]) == 0
    write(repo, "b.md", f"{IP}\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "c2")
    assert run(["--repo", str(repo), "--rev", "HEAD"]) == 1


def test_history_mode_finds_content_deleted_later(repo, capsys):
    write(repo, "a.md", f"board {IP}\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "adds sensitive")
    write(repo, "a.md", "now clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "removes it")
    assert run(["--repo", str(repo), "--rev", "HEAD"]) == 0              # the tip is clean ...
    capsys.readouterr()
    assert run(["--repo", str(repo), "--history", "HEAD"]) == 1          # ... the history is not
    assert "internal-service-address" in capsys.readouterr().out


def test_history_mode_scans_commit_messages_and_authors(repo, capsys):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", f"see {JOB}")
    assert run(["--repo", str(repo), "--history", "HEAD"]) == 1
    assert "commit:" in capsys.readouterr().out


def test_baseline_history_accepts_already_public_findings(repo, capsys):
    write(repo, "a.md", f"board {IP}\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "public baseline with an old exposure")
    git(repo, "branch", "public")
    write(repo, "b.md", "new clean file\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "candidate adds only clean content")
    assert run(["--repo", str(repo), "--history", "HEAD", "--baseline-history", "public"]) == 0
    assert "accepted as already-public" in capsys.readouterr().out
    # a NEW finding is still reported
    write(repo, "c.md", f"{DRIVE}\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "candidate adds a new exposure")
    assert run(["--repo", str(repo), "--history", "HEAD", "--baseline-history", "public"]) == 1


def test_history_range_expression_limits_the_scan(repo):
    write(repo, "a.md", f"{IP}\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "old")
    git(repo, "branch", "base")
    write(repo, "b.md", "ok\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "new")
    assert run(["--repo", str(repo), "--history", "HEAD ^base"]) == 0
    assert run(["--repo", str(repo), "--history", "HEAD"]) == 1


def test_script_runs_as_a_program(tmp_path):
    write(tmp_path, "a.md", "clean\n")
    p = subprocess.run([sys.executable, str(SCRIPT), "--root", str(tmp_path)], capture_output=True, text=True)
    assert p.returncode == 0 and "clean" in p.stdout


# ---------------------------------------------------------------------------- forbidden (unpublished) commits
def test_forbid_commits_detects_reachable_private_commit(repo, tmp_path, capsys):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "public one")
    git(repo, "branch", "public")
    write(repo, "b.md", "clean too\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "private commit that must stay unpublished")
    private_sha = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    lst = write(tmp_path / "_p", "forbid.txt", "# unpublished commits\n" + private_sha[:12] + "\n")
    # reachable from the candidate: the guard fails even though the content itself is clean
    assert run(["--repo", str(repo), "--history", "HEAD", "--forbid-commits", str(lst)]) == 1
    assert "forbidden-commit-reachable" in capsys.readouterr().out
    # not reachable from the public branch: passes
    assert run(["--repo", str(repo), "--history", "public", "--forbid-commits", str(lst)]) == 0


def test_forbid_commits_rejects_malformed_list(repo, tmp_path):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "c")
    lst = write(tmp_path / "_p", "bad.txt", "not-a-commit\n")
    assert run(["--repo", str(repo), "--history", "HEAD", "--forbid-commits", str(lst)]) == 2


def test_forbid_commits_requires_history_mode(repo, tmp_path):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "c")
    lst = write(tmp_path / "_p", "f.txt", "abcdef1\n")
    with pytest.raises(SystemExit) as e:
        run(["--repo", str(repo), "--rev", "HEAD", "--forbid-commits", str(lst)])
    assert e.value.code == 2


def test_history_range_that_resolves_to_no_commits_is_an_error(repo):
    write(repo, "a.md", "clean\n")
    git(repo, "add", "."); git(repo, "commit", "-qm", "c")
    assert run(["--repo", str(repo), "--history", "HEAD", "--baseline-history=--remotes=nothing/*"]) == 2
    assert run(["--repo", str(repo), "--history", "no-such-branch"]) == 2


def test_history_scan_handles_non_ascii_commit_messages_and_authors(repo):
    write(repo, "a.md", "clean\n")
    git(repo, "add", ".")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Zo\u00eb \u00c5ngstr\u00f6m", "-c", "user.email=t@example.invalid",
                    "commit", "-qm", "caf\u00e9 \u2014 na\u00efve \u2192 \u65e5\u672c\u8a9e"], check=True, capture_output=True)
    assert run(["--repo", str(repo), "--history", "HEAD"]) == 0
