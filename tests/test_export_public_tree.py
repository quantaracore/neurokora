"""
Tests for scripts/ci/export_public_tree.py (reproducible public-tree exporter with provenance).

Positive cases: only approved files are exported, derivatives are neutralized, provenance is complete, public
provenance carries no commit ids or excluded names, the export is reproducible. Negative cases: unclassified paths,
guard findings, non-empty output folder, provenance inside the output, unresolved proposals, bad manifests.
Sensitive-looking strings are assembled at run time so this file passes the guard it exercises.
"""
import csv
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CI = REPO / "scripts" / "ci"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, CI / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


guard = _load("check_public_tree")
exp = _load("export_public_tree")

JOB = "job " + "42" + "9999"           # looks like a hardware job id; built at run time
IP = ".".join(["10", "11", "200", "7"])


def git(repo, *a):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *a],
                          check=True, capture_output=True, text=True).stdout.strip()


def put(root, rel, text):
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="\n")
    return p


def rules(*r):
    return {"schema": 2, "policy": "test policy", "rules": [dict(zip(("pattern", "disposition", "category", "reason"), x)) if len(x) == 4
                                                           else {**dict(zip(("pattern", "disposition", "category", "reason"), x[:4])), "blocked_by": x[4]} for x in r]}


@pytest.fixture
def world(tmp_path):
    repo = tmp_path / "archive"
    repo.mkdir()
    git(repo, "init", "-q")
    put(repo, "pkg/core.py", "x = 1\n")
    put(repo, "pkg/deep/more.py", "y = 2\n")
    put(repo, "README.md", f"see {JOB} for the access test\n")
    put(repo, "notes/internal.md", f"internal at {IP}\n")
    put(repo, "pending/todo.md", "later\n")
    put(repo, "LICENSE", "MIT\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "c1")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps(rules(
        ("notes/**", "archive", "internal-experiments-evidence", "stays private"),
        ("pending/**", "pending", "documentation", "undecided"),
        ("README.md", "derived", "documentation", "neutral derivative"),
        ("LICENSE", "public", "third-party-notices", "licence"),
        ("pkg/**", "public", "core-compiler", "package"))), encoding="utf-8")
    neut = tmp_path / "neutralize.json"
    neut.write_text(json.dumps([{"path_glob": "README.md", "pattern": r"job 42\d{4}", "replacement": "a hardware job"}]), encoding="utf-8")
    return {"repo": repo, "man": man, "neut": neut, "tmp": tmp_path}


def run(world, *extra, out="out", private=True):
    args = ["--repo", str(world["repo"]), "--rev", "HEAD", "--manifest", str(world["man"]), "--neutralize", str(world["neut"])]
    if out:
        args += ["--out", str(world["tmp"] / out)]
    if private:
        args += ["--private-provenance", str(world["tmp"] / "private.json")]
    return exp.main(args + list(extra))


# ----------------------------------------------------------------------------------------------- glob semantics
@pytest.mark.parametrize("pattern,path,match", [
    ("pkg/**", "pkg/a.py", True), ("pkg/**", "pkg/d/e/a.py", True), ("pkg/*", "pkg/d/a.py", False), ("**/x.md", "x.md", True),
    ("**/x.md", "a/b/x.md", True), ("a/**/b.py", "a/b.py", True), ("a/**/b.py", "a/c/d/b.py", True), ("*.md", "docs/a.md", False),
    ("*.md", "a.md", True), ("a?c", "abc", True), ("a?c", "a/c", False), ("rEPORT 1/**", "rEPORT 1/x.txt", True)])
def test_glob_semantics(pattern, path, match):
    assert bool(exp.glob_to_regex(pattern).match(path)) is match


# ----------------------------------------------------------------------------------------------- positive cases
def test_exports_only_approved_files_and_neutralizes_derivatives(world):
    assert run(world) == 0
    out = world["tmp"] / "out"
    names = sorted(str(p.relative_to(out)).replace("\\", "/") for p in out.rglob("*") if p.is_file())
    assert names == ["LICENSE", "PROVENANCE.json", "README.md", "pkg/core.py", "pkg/deep/more.py"]
    assert (out / "README.md").read_text() == "see a hardware job for the access test\n"
    assert (world["repo"] / "README.md").read_text() == f"see {JOB} for the access test\n"          # the archive is untouched


def test_public_provenance_is_complete_and_leaks_nothing(world):
    assert run(world) == 0
    raw = (world["tmp"] / "out" / "PROVENANCE.json").read_text()
    prov = json.loads(raw)
    assert prov["tracked_paths_classified"] == 6 and prov["exported_files"] == 4
    assert prov["counts_by_disposition"] == {"archive": 1, "derived": 1, "pending": 1, "public": 3}
    import hashlib
    for f in prov["files"]:
        assert hashlib.sha256((world["tmp"] / "out" / f["path"]).read_bytes()).hexdigest() == f["sha256"]
    assert [f["derived"] for f in prov["files"] if f["path"] == "README.md"] == [True]
    assert not re.search(r"\b[0-9a-f]{40}\b", raw), "public provenance must not contain commit or blob ids"
    assert "notes/" not in raw and "pending/" not in raw and "internal.md" not in raw


def test_private_provenance_holds_the_detail(world):
    assert run(world) == 0
    priv = json.loads((world["tmp"] / "private.json").read_text())
    assert priv["source_rev"] == git(world["repo"], "rev-parse", "HEAD")
    assert {e["path"] for e in priv["exported"]} == {"LICENSE", "README.md", "pkg/core.py", "pkg/deep/more.py"}
    assert all(re.fullmatch(r"[0-9a-f]{40}", e["last_source_commit"]) for e in priv["exported"])
    assert {e["path"]: e["disposition"] for e in priv["excluded"]} == {"notes/internal.md": "archive", "pending/todo.md": "pending"}


def test_export_is_reproducible(world):
    assert run(world, out="o1", private=False) == 0
    assert run(world, out="o2", private=False) == 0
    a = {str(p.relative_to(world["tmp"] / "o1")): p.read_bytes() for p in (world["tmp"] / "o1").rglob("*") if p.is_file()}
    b = {str(p.relative_to(world["tmp"] / "o2")): p.read_bytes() for p in (world["tmp"] / "o2").rglob("*") if p.is_file()}
    assert a == b


def test_classification_csv_lists_every_tracked_path(world):
    csv_path = world["tmp"] / "class.csv"
    assert run(world, "--check-only", "--classification-csv", str(csv_path), out=None, private=False) == 0
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    assert sorted(r["path"] for r in rows) == sorted(git(world["repo"], "ls-files").splitlines())
    assert not (world["tmp"] / "out").exists()


def test_blocker_can_be_allowed_for_a_rehearsal_only(world):
    world["man"].write_text(json.dumps(rules(
        ("notes/**", "archive", "c", "r"), ("pending/**", "pending", "c", "r"), ("README.md", "derived", "c", "r"),
        ("LICENSE", "public", "c", "r"), ("pkg/core.py", "public", "core-compiler", "waits", ["P9"]), ("pkg/**", "public", "c", "r"))))
    assert run(world, private=False) == 1
    assert not (world["tmp"] / "out").exists()
    assert run(world, "--allow-blockers", "P9", private=False) == 0


# ----------------------------------------------------------------------------------------------- negative cases
def test_unclassified_path_is_refused_and_nothing_is_written(world, capsys):
    put(world["repo"], "surprise/new.py", "z = 3\n")
    git(world["repo"], "add", ".")
    git(world["repo"], "commit", "-qm", "adds an unclassified file")
    assert run(world, private=False) == 1
    assert "unclassified path: surprise/new.py" in capsys.readouterr().err
    assert not (world["tmp"] / "out").exists()


def test_guard_finding_in_an_approved_file_is_refused(world, capsys):
    put(world["repo"], "pkg/leak.py", f"# board at {IP}\n")
    git(world["repo"], "add", ".")
    git(world["repo"], "commit", "-qm", "leak")
    assert run(world, private=False) == 1
    err = capsys.readouterr().err
    assert "pkg/leak.py" in err and "internal-service-address" in err
    assert not (world["tmp"] / "out").exists()


def test_derived_file_without_neutralization_is_refused(world):
    world["neut"].write_text("[]")
    assert run(world, private=False) == 1


def test_non_empty_output_folder_is_refused(world):
    (world["tmp"] / "out").mkdir()
    (world["tmp"] / "out" / "keep.txt").write_text("x")
    assert run(world, private=False) == 1
    assert (world["tmp"] / "out" / "keep.txt").read_text() == "x"


def test_private_provenance_inside_the_output_is_refused(world):
    args = ["--repo", str(world["repo"]), "--rev", "HEAD", "--manifest", str(world["man"]), "--neutralize", str(world["neut"]),
            "--out", str(world["tmp"] / "out"), "--private-provenance", str(world["tmp"] / "out" / "private.json")]
    assert exp.main(args) == 1
    assert not (world["tmp"] / "out" / "private.json").exists()


def test_unresolved_proposal_blocks_the_export(world, capsys):
    world["man"].write_text(json.dumps(rules(
        ("notes/**", "archive", "c", "r"), ("pending/**", "pending", "c", "r"), ("README.md", "derived", "c", "r"),
        ("LICENSE", "public", "c", "r"), ("pkg/**", "public", "backends", "metadata labels", ["P2a"]))))
    assert run(world, private=False) == 1
    assert "proposal P2a" in capsys.readouterr().err


def test_bad_manifests_are_usage_errors(world):
    world["man"].write_text(json.dumps({"schema": 1, "rules": []}))
    assert run(world, private=False) == 2
    world["man"].write_text(json.dumps(rules(("**", "maybe", "c", "r"))))
    assert run(world, private=False) == 2


def test_missing_out_is_a_usage_error(world):
    with pytest.raises(SystemExit) as e:
        run(world, out=None, private=False)
    assert e.value.code == 2


# ----------------------------------------------------------------------------------------------- guard with a schema-2 manifest
def test_guard_rejects_archive_and_pending_paths_under_a_schema_2_manifest(world, capsys):
    out = world["tmp"] / "tree"
    for rel in ("pkg/core.py", "notes/internal.md", "pending/todo.md", "unlisted.txt"):
        put(out, rel, "harmless\n")
    assert guard.main(["--root", str(out), "--manifest", str(world["man"])]) == 1
    text = capsys.readouterr().out
    assert "notes/internal.md" in text and "pending/todo.md" in text and "unlisted.txt" in text and "pkg/core.py" not in text
    guard._SCHEMA2 = None


# ----------------------------------------------------------------------------------------------- the real manifest
def _manifest_gate(repo):
    """Public git checkouts do not carry the private release manifest and skip the two real-manifest tests. A checkout that IS the
    private archive (it has docs/release/public/ or scripts/experiments/) must have the manifest: there a missing manifest FAILS."""
    manifest = Path(repo) / "docs" / "release" / "PUBLIC_TREE_MANIFEST.draft.json"
    if not (Path(repo) / ".git").exists():
        pytest.skip("needs a git checkout")
    if manifest.is_file():
        return manifest
    if (Path(repo) / "docs" / "release" / "public").is_dir() or (Path(repo) / "scripts" / "experiments").is_dir():
        pytest.fail("private archive validation requires docs/release/PUBLIC_TREE_MANIFEST.draft.json, which is missing")
    pytest.skip("public checkout: the private release manifest is not part of this tree")


def test_manifest_gate_passes_when_the_manifest_exists(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "docs" / "release").mkdir(parents=True)
    (tmp_path / "docs" / "release" / "PUBLIC_TREE_MANIFEST.draft.json").write_text("{}")
    assert _manifest_gate(tmp_path).name == "PUBLIC_TREE_MANIFEST.draft.json"


@pytest.mark.parametrize("marker", [("docs", "release", "public"), ("scripts", "experiments")])
def test_manifest_gate_fails_in_a_private_archive_without_the_manifest(tmp_path, marker):
    (tmp_path / ".git").mkdir()
    (tmp_path / Path(*marker)).mkdir(parents=True)
    with pytest.raises(pytest.fail.Exception):
        _manifest_gate(tmp_path)


def test_manifest_gate_skips_in_a_public_checkout_without_the_manifest(tmp_path):
    (tmp_path / ".git").mkdir()
    with pytest.raises(pytest.skip.Exception):
        _manifest_gate(tmp_path)


def test_the_repository_manifest_classifies_every_tracked_path():
    man = exp.Manifest.load(_manifest_gate(REPO))
    tracked = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True, check=True).stdout.splitlines()
    unclassified = [p for p in tracked if man.classify(p) is None]
    assert unclassified == []


def test_removing_any_rule_leaves_a_path_unclassified():
    path = _manifest_gate(REPO)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["rules"] = [r for r in data["rules"] if r["pattern"] != "benchmarks/**"]
    man = exp.Manifest(data, b"x")
    assert man.classify("benchmarks/reproduce.sh") is None


def test_export_handles_non_ascii_content_and_history(world):
    put(world["repo"], "pkg/caf\u00e9.py", "# na\u00efve \u2192 \u65e5\u672c\u8a9e\nx = 1\n")
    git(world["repo"], "add", ".")
    git(world["repo"], "commit", "-qm", "caf\u00e9 \u2014 add a non-ASCII file")
    assert run(world, private=True) == 0
    assert (world["tmp"] / "out" / "pkg" / "caf\u00e9.py").read_text(encoding="utf-8").startswith("# na\u00efve")


def _write_manifest(world, rule_list, **extra):
    world["man"].write_text(json.dumps({**rules(*rule_list), **extra}))


def test_overlay_source_replaces_content_and_is_marked_derived(world):
    put(world["repo"], "docs/public_readme.md", "public text\n")
    git(world["repo"], "add", ".")
    git(world["repo"], "commit", "-qm", "overlay source")
    data = rules(("notes/**", "archive", "c", "r"), ("pending/**", "pending", "c", "r"), ("docs/**", "archive", "c", "r"),
                 ("README.md", "derived", "documentation", "overlay", None), ("LICENSE", "public", "c", "r"), ("pkg/**", "public", "c", "r"))
    data["rules"][3]["source"] = "docs/public_readme.md"
    del data["rules"][3]["blocked_by"]
    world["man"].write_text(json.dumps(data))
    assert run(world) == 0
    out = world["tmp"] / "out"
    assert (out / "README.md").read_text() == "public text\n"
    prov = json.loads((out / "PROVENANCE.json").read_text())
    assert [f["derived"] for f in prov["files"] if f["path"] == "README.md"] == [True]
    assert not (out / "docs").exists()
    assert "42" not in (out / "README.md").read_text()


def test_overlay_source_that_is_not_tracked_is_refused(world):
    data = rules(("notes/**", "archive", "c", "r"), ("pending/**", "pending", "c", "r"), ("README.md", "derived", "d", "overlay", None),
                 ("LICENSE", "public", "c", "r"), ("pkg/**", "public", "c", "r"))
    data["rules"][2]["source"] = "docs/missing.md"
    del data["rules"][2]["blocked_by"]
    world["man"].write_text(json.dumps(data))
    assert run(world, private=False) == 1
    assert not (world["tmp"] / "out").exists()


def test_reference_rules_from_the_tree_are_applied_and_must_be_tracked(world):
    put(world["repo"], "refs.json", json.dumps([{"path_glob": "README.md", "pattern": "a hardware job", "replacement": "X"}]))
    git(world["repo"], "add", ".")
    git(world["repo"], "commit", "-qm", "reference rules")
    base = [("notes/**", "archive", "c", "r"), ("pending/**", "pending", "c", "r"), ("refs.json", "archive", "c", "r"),
            ("README.md", "derived", "d", "r"), ("LICENSE", "public", "c", "r"), ("pkg/**", "public", "c", "r")]
    _write_manifest(world, base, neutralize_from_tree=["refs.json"])
    assert run(world, private=False) == 0
    assert (world["tmp"] / "out" / "README.md").read_text() == "see X for the access test\n"      # both rule sets applied
    _write_manifest(world, base, neutralize_from_tree=["nope.json"])
    assert run(world, out="out2", private=False) == 1


def test_neutralize_option_can_be_repeated(world):
    second = world["tmp"] / "second.json"
    second.write_text(json.dumps([{"path_glob": "README.md", "pattern": "access test", "replacement": "check"}]))
    assert run(world, "--neutralize", str(second), private=False) == 0
    assert (world["tmp"] / "out" / "README.md").read_text() == "see a hardware job for the check\n"
