"""Distribution metadata of neurokora and of the legacy neurocuda compatibility distribution (repository checkouts only)."""
import re
import tomllib
from pathlib import Path

import pytest

import neurokora

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "packaging" / "legacy-neurocuda"
pytestmark = pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file() or not LEGACY.is_dir(),
                                reason="needs a repository checkout (pyproject.toml and packaging/)")


def _toml(path):
    return tomllib.loads((ROOT / path).read_text(encoding="utf-8"))


def test_main_distribution_metadata():
    p = _toml("pyproject.toml")["project"]
    assert p["name"] == "neurokora" and p["version"] == neurokora.__version__ == "0.3.0rc2"
    assert p["license"] == "MIT" and p["license-files"] == ["LICENSE", "NOTICE"] and p["readme"] == "README.pypi.md"
    assert all("quantaracore/neurokora" in u for u in p["urls"].values()) and not any("Krishnav1" in u for u in p["urls"].values())


def test_release_minimums_and_tested_python_classifiers():
    # NC-MIG-07B-4 (Track C): minimums are the oldest versions on which the full public suite was run; only Python 3.12 was tested.
    p = _toml("pyproject.toml")["project"]
    assert sorted(p["dependencies"]) == ["numpy>=1.26.0", "snntorch>=0.9.0", "torch>=2.14.0"]
    versions = [c for c in p["classifiers"] if c.startswith("Programming Language :: Python :: 3.")]
    assert versions == ["Programming Language :: Python :: 3.12"]


def test_both_distributions_require_python_312_or_later():
    # NC-MIG-07B-5 (D-40): only Python 3.12 has been validated; older versions are refused at install time.
    assert _toml("pyproject.toml")["project"]["requires-python"] == ">=3.12"
    assert _toml("packaging/legacy-neurocuda/pyproject.toml")["project"]["requires-python"] == ">=3.12"
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'python-version: ["3.12"]' in ci and '"3.10"' not in ci and '"3.11"' not in ci


def test_brand_notice_uses_the_approved_wording_and_claims_no_trademark_status():
    # NC-MIG-07B-5 (D-39)
    text = (ROOT / "assets" / "brand" / "README.md").read_text(encoding="utf-8")
    assert "Neurokora is a project of QuantaraCore Technologies LLP." in text
    assert "The software's MIT licence does not constitute a grant of trademark rights." in text
    assert "(Wording to be confirmed" not in text and "draft" not in text.lower()
    assert "registered trademark" not in text.lower() and "\u00ae" not in text


def test_neurokora_distribution_ships_only_the_neurokora_package():
    inc = _toml("pyproject.toml")["tool"]["setuptools"]["packages"]["find"]["include"]
    assert set(inc) == {"neurokora", "neurokora.*"}
    assert not (ROOT / "neurocuda").exists(), "neurocuda/ belongs to the legacy distribution only"


def test_all_extra_excludes_neurobench_and_tonic():
    extras = _toml("pyproject.toml")["project"]["optional-dependencies"]
    flat = " ".join(extras["all"]).lower()
    assert "neurobench" not in flat and "tonic" not in flat
    assert "neurobench" in extras and "tonic" in extras                # still available as separate extras


def test_legacy_distribution_owns_only_the_neurocuda_directory_and_depends_on_neurokora():
    main, legacy = _toml("pyproject.toml")["project"], _toml("packaging/legacy-neurocuda/pyproject.toml")
    t = legacy["project"]
    assert t["name"] == "neurocuda" and t["version"] == main["version"]
    assert t["dependencies"] == ["neurokora>=0.3.0rc2,<0.4"]
    assert legacy["tool"]["setuptools"]["packages"]["find"]["include"] == ["neurocuda"]
    want = {k for k in main["optional-dependencies"] if k != "dev"}
    assert set(t["optional-dependencies"]) == want
    for k, v in t["optional-dependencies"].items():
        assert v == [f"neurokora[{k}]>=0.3.0rc2,<0.4"]
    for f in ("LICENSE", "NOTICE"):
        assert (LEGACY / f).read_bytes() == (ROOT / f).read_bytes()
    assert sorted(p.relative_to(LEGACY).as_posix() for p in (LEGACY / "neurocuda").rglob("*.py")) == ["neurocuda/__init__.py"]
    assert not list(LEGACY.rglob("*.pth")) and not list(ROOT.joinpath("neurokora").rglob("*.pth"))      # no startup hooks


def test_no_startup_hook_in_any_distribution():
    for path in [ROOT / "pyproject.toml", LEGACY / "pyproject.toml", ROOT / "MANIFEST.in"]:
        assert ".pth" not in path.read_text(encoding="utf-8")


def test_pypi_readme_is_pypi_safe_and_in_sync_with_the_github_readme():
    pypi = (ROOT / "README.pypi.md").read_text(encoding="utf-8")
    assert "<picture" not in pypi and "<source" not in pypi
    targets = re.findall(r"\]\(([^)\s]+)\)", pypi) + re.findall(r'src="([^"]+)"', pypi) + re.findall(r"(?<![\w(\"/])(https?://\S+)", pypi)
    for t in re.findall(r"\]\(([^)\s]+)\)", pypi) + re.findall(r'src="([^"]+)"', pypi):
        assert t.startswith(("https://", "#")), t                     # no relative links or images on PyPI
    code = lambda s: re.search(r"```python\n(import torch.*?)```", s, re.S).group(1)
    assert code(pypi) == code((ROOT / "README.md").read_text(encoding="utf-8"))


def test_brand_notes_carry_no_draft_rights_wording():
    text = (ROOT / "assets/brand/README.md").read_text(encoding="utf-8").lower()
    assert "draft" not in text and "to be confirmed" not in text


def test_relative_links_in_the_readme_and_docs_resolve():
    for md in [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]:
        base = md.parent
        for t in re.findall(r"\]\(([^)\s#]+)(?:#[^)]*)?\)", md.read_text(encoding="utf-8")):
            if t.startswith(("http://", "https://", "mailto:")):
                continue
            assert (base / t).exists(), f"{md.name}: broken link {t}"
