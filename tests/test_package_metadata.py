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
    assert p["name"] == "neurokora" and p["version"] == neurokora.__version__ == "0.3.0rc3"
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
    assert t["dependencies"] == ["neurokora>=0.3.0rc3,<0.4"]
    assert legacy["tool"]["setuptools"]["packages"]["find"]["include"] == ["neurocuda"]
    want = {k for k in main["optional-dependencies"] if k != "dev"}
    assert set(t["optional-dependencies"]) == want
    for k, v in t["optional-dependencies"].items():
        assert v == [f"neurokora[{k}]>=0.3.0rc3,<0.4"]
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


# ---- NC-MIG-07B-10: documentation is checked against the package metadata ---------------------------------------------------

def _names(specs):
    return {re.split(r"[<>=!~\[; ]", s, maxsplit=1)[0].lower() for s in specs}


def _documented_all(text):
    m = re.search(r"The `all` extra installs ((?:`[^`]+`(?:, | and )?)+)", text)
    assert m, "the documented list of the `all` extra was not found"
    return set(re.findall(r"`([^`]+)`", m.group(1)))


@pytest.mark.parametrize("doc", ["README.md", "README.pypi.md"])
def test_documented_all_extra_equals_the_metadata(doc):
    extras = _toml("pyproject.toml")["project"]["optional-dependencies"]
    assert _documented_all((ROOT / doc).read_text(encoding="utf-8")) == _names(extras["all"])
    assert "safetensors" in _names(extras["all"])


def test_all_extra_excludes_licence_sensitive_packages_and_the_lava_sdk():
    extras = _toml("pyproject.toml")["project"]["optional-dependencies"]
    assert not ({"neurobench", "tonic", "lava", "lava-nc"} & _names(extras["all"]))
    assert not any("lava-nc" in s.lower() for group in extras.values() for s in group)


@pytest.mark.parametrize("doc", ["README.md", "README.pypi.md"])
def test_lava_extra_is_documented_as_the_nir_packages_without_the_lava_sdk(doc):
    extras = _toml("pyproject.toml")["project"]["optional-dependencies"]
    assert extras["lava"] == extras["nir"]
    text = " ".join((ROOT / doc).read_text(encoding="utf-8").split())
    assert "same packages as `nir`" in text and "does **not** install the Lava SDK" in text and "Python <3.11" in text
    assert "simulator fallback" in text


@pytest.mark.parametrize("doc", ["README.md", "README.pypi.md", "docs/MIGRATION.md", "docs/RELEASE_NOTES_0.3.0.md"])
def test_install_instructions_do_not_describe_the_state_of_a_package_index(doc):
    text = " ".join((ROOT / doc).read_text(encoding="utf-8").split()).lower()
    for phrase in ("nothing has been published", "once published", "when the release candidate is published", "until it is, install"):
        assert phrase not in text, f"{doc}: {phrase!r}"


@pytest.mark.parametrize("doc", ["README.md", "README.pypi.md", "docs/MIGRATION.md"])
def test_prerelease_commands_name_the_exact_version_and_do_not_recommend_pre(doc):
    version = _toml("pyproject.toml")["project"]["version"]
    text = (ROOT / doc).read_text(encoding="utf-8")
    assert f"pip install neurokora=={version}" in text
    assert "pip install --pre" not in text and "--extra-index-url" not in text


def test_python_312_requirement_and_the_old_release_consequence_are_documented():
    text = " ".join((ROOT / "docs" / "MIGRATION.md").read_text(encoding="utf-8").split())
    assert "Python 3.10 and 3.11" in text and "you stay on 0.2.0 without an error" in text
    for doc in ("README.md", "README.pypi.md", "docs/RELEASE_NOTES_0.3.0.md"):
        t = " ".join((ROOT / doc).read_text(encoding="utf-8").split())
        assert "3.10" in t and "0.2.0" in t and ">=3.12" in t, doc


def test_both_distributions_share_one_version_and_the_legacy_floor_is_that_version():
    version = _toml("pyproject.toml")["project"]["version"]
    legacy = _toml("packaging/legacy-neurocuda/pyproject.toml")["project"]
    assert legacy["version"] == version == neurokora.__version__
    assert legacy["dependencies"] == [f"neurokora>={version},<0.4"]
    for pin in re.findall(r"neurokora(?:\[\w+\])?>=([^,\"]+),<0.4", (LEGACY / "pyproject.toml").read_text(encoding="utf-8")):
        assert pin == version


def test_hub_has_no_unused_namespace_constant_or_personal_account_name():
    import neurokora.hub as hub
    source = Path(hub.__file__).read_text(encoding="utf-8")  # the imported module: also valid when the tests run against an installed wheel
    assert not hasattr(hub, "_HF_NAMESPACE") and "_HF_NAMESPACE" not in source and "Krishnav" not in source
