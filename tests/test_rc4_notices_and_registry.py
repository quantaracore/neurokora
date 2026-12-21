"""rc4: notices and affiliation are consistent across the files that ship; the hub registry publishes no figures (repository checkouts only)."""
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = ROOT / "packaging" / "legacy-neurocuda"
pytestmark = pytest.mark.skipif(not (ROOT / "pyproject.toml").is_file() or not LEGACY.is_dir(),
                                reason="needs a repository checkout (pyproject.toml and packaging/)")
AFFILIATION = "Neurokora is an open-source project of QuantaraCore Technologies LLP, maintained by Krishna Varma."
HOLDER = "Copyright (c) 2026 Krishna Varma"


def _text(rel):
    return " ".join((ROOT / rel).read_text(encoding="utf-8").split())


def test_licence_and_notice_name_the_author_and_both_copies_are_identical():
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").splitlines()[2] == HOLDER
    for name in ("LICENSE", "NOTICE"):
        assert (ROOT / name).read_bytes() == (LEGACY / name).read_bytes(), name
    assert "NeuroCUDA" not in (ROOT / "LICENSE").read_text(encoding="utf-8")


def test_notice_is_final_and_makes_no_statement_about_a_transfer_of_copyright():
    text = _text("NOTICE")
    assert AFFILIATION in text and HOLDER in text
    for word in ("DRAFT", "draft", "intended", "pending", "subject to confirmation", "Until that confirmation"):
        assert word not in text, word
    assert "assign" not in text.lower() and "transfer" not in text.lower()
    assert "AI coding assistants (Claude, Cursor)" in text and "Bu et al." in text and "ICLR 2022" in text


@pytest.mark.parametrize("doc", ["README.md", "README.pypi.md", "packaging/legacy-neurocuda/README.md"])
def test_readmes_carry_the_affiliation_and_no_draft_wording(doc):
    text = _text(doc)
    assert AFFILIATION in text
    assert "NOTICE is a draft" not in text and "intended to be QuantaraCore" not in text


def test_both_distributions_list_the_maintainer_and_not_the_llp_as_author():
    for f in ("pyproject.toml", "packaging/legacy-neurocuda/pyproject.toml"):
        p = tomllib.loads((ROOT / f).read_text(encoding="utf-8"))["project"]
        assert p["authors"] == [{"name": "Krishna Varma"}] and p["maintainers"] == [{"name": "Krishna Varma"}], f


def test_hub_registry_publishes_no_numeric_performance_figure():
    from neurokora import hub
    forbidden = {"ann_accuracy", "ann_accuracy_std", "snn_accuracy", "snn_accuracy_std", "gap", "sparsity", "sparsity_std", "num_seeds",
                 "energy_per_inference_uj", "energy_vs_ann_pct", "ann_solved", "snn_solved", "snn_solved_best", "snn_solved_mean", "snn_solved_std"}
    for name, entry in hub.MODEL_REGISTRY.items():
        assert not (forbidden & set(entry)), name
        for key, value in entry.items():
            assert not (isinstance(value, str) and re.search(r"\d+(\.\d+)?\s?%", value)), (name, key)
    assert hub.METRICS_STATUS == "not published"
    for row in hub.list():
        assert row["snn_accuracy"] in ("not published", "planned") and row["gap"] is None
    for row in hub.search("snn"):
        assert row["snn_accuracy"] in ("not published", "planned")
    # descriptions, tasks, shapes and evidence labels are still there
    for name, entry in hub.MODEL_REGISTRY.items():
        assert {"task", "category", "description", "validation_status", "status", "params", "tags"} <= set(entry), name


def test_old_helper_names_are_gone_and_the_new_helper_is_the_only_floor_estimator():
    import neurokora.models as models
    import neurokora.qcfs as qcfs
    assert not hasattr(models, "GradFloor") and not hasattr(models, "myfloor") and not hasattr(qcfs, "myfloor")
    from neurokora._straight_through import straight_through_floor
    assert models.straight_through_floor is straight_through_floor and qcfs.straight_through_floor is straight_through_floor
