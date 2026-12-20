"""Returned metadata must not claim more than the repository can support (NC-MIG-07B-2).

Keys and value types of the returned dictionaries are preserved; these tests pin the conservative wording and the additive keys that replaced
unsupported statements. They do not touch numerical results.
"""
import copy
import re

import pytest
import torch

import neurocuda as nc
from neurocuda import hub
from neurocuda.backends import get_backend
from neurocuda.export import fpga_pipeline
from neurocuda.neurobench import NeuroBenchReport

from test_compile_backends import T_STEPS, TinyLeakySNN

BANNED = re.compile(
    r"bit-accurate|bit-equivalent|production-ready|\bproven\b|real (analog )?silicon|matches Loihi 2|\bbeats\b|energy reduction|"
    r"ready for (loihi|deployment)|100% reliable|always reaches|coming q\d|expected to reach|measured at system level|<1\u00b5s",
    re.I)

EXPECTED_BACKENDS = {"gpu", "cpu", "loihi", "loihi3", "loihi2_lava", "loihi2_hw", "simulator", "spinnaker", "spinnaker1",
                     "brainscales2", "brainscales", "bss2"}
HARDWARE_TARGETS = ("loihi", "loihi3", "loihi2_lava", "loihi2_hw", "spinnaker", "spinnaker1", "brainscales2", "brainscales", "bss2")


@pytest.fixture
def tiny():
    torch.manual_seed(0)
    return TinyLeakySNN()


# ----------------------------------------------------------------------------------------------- backend registry
def test_backend_names_and_value_types_are_preserved():
    lb = nc.list_backends()
    assert set(lb) == EXPECTED_BACKENDS and all(isinstance(v, str) and v for v in lb.values())


@pytest.mark.parametrize("name", HARDWARE_TARGETS)
def test_hardware_target_descriptions_do_not_claim_validation(name):
    d = nc.list_backends()[name]
    assert not BANNED.search(d), d
    assert "not validated" in d or "is validated here" in d, d      # "not validated ..." or "no ... execution is validated here"


def test_alias_names_keep_their_descriptions():
    lb = nc.list_backends()
    assert lb["loihi"] == lb["loihi3"] and lb["spinnaker"] == lb["spinnaker1"] and lb["brainscales2"] == lb["bss2"]


def test_target_flags_are_unchanged_and_describe_the_target():
    assert get_backend("spinnaker").is_simulator is False and get_backend("spinnaker").hardware_type == "physical_silicon"
    assert get_backend("brainscales2").is_simulator is False and get_backend("brainscales2").hardware_type == "physical_silicon"
    assert get_backend("loihi").is_simulator is True


# ----------------------------------------------------------------------------------------------- returned dictionaries
def test_loihi_estimates_say_they_are_estimates(tiny):
    result = nc.compile(copy.deepcopy(tiny), target="loihi", T=T_STEPS)
    energy = result["metadata"]["energy"]
    assert "estimate_basis" in energy and "not measured" in energy["estimate_basis"]
    assert "not Loihi 2 hardware" in energy["hardware"]
    for key in ("loihi_energy_uj", "gpu_energy_uj", "energy_ratio", "total_synapses", "total_neurons"):
        assert key in energy                                           # keys preserved


def test_spinnaker_benchmark_and_script(tiny):
    be = get_backend("spinnaker")
    compiled = be.compile(copy.deepcopy(tiny), T=T_STEPS)
    bm = be.benchmark(compiled)
    assert "estimate_basis" in bm and "not measured" in bm["estimate_basis"]
    for key in ("hardware", "latency_ms", "energy_uj_per_inference", "power_mw", "energy_vs_gpu_ratio"):
        assert key in bm
    script = be.run(compiled, sim_time_ms=10.0, submit=False)["script"]
    assert "NEUROCUDA_SPINNAKER_SUCCESS" in script                    # success marker preserved
    assert not re.search(r"verified|validated|proves|measured", script, re.I)


def test_brainscales_notes_do_not_claim_measurements(tiny):
    be = get_backend("brainscales2")
    compiled = be.compile(copy.deepcopy(tiny), T=T_STEPS)
    out = be.run(compiled, submit=False)
    assert "NEUROCUDA_BSS2_SUCCESS" in out["script"]
    assert isinstance(out["execution_steps"], list) and not BANNED.search(" ".join(out["execution_steps"]))
    bm = be.benchmark(compiled)
    assert isinstance(bm["energy_note"], str) and "not measured" in bm["energy_note"] and not BANNED.search(bm["energy_note"])
    assert isinstance(bm["latency_note"], str) and "not measured" in bm["latency_note"] and not BANNED.search(bm["latency_note"])


def test_loihi2_hw_metadata_labels_the_actual_execution_mode(tiny):
    pytest.importorskip("nir", reason="loihi2 compile exports NIR; install the nir extra")
    result = nc.compile(copy.deepcopy(tiny), target="loihi2_hw", T=T_STEPS)
    mode = result["compiled_model"].execution_mode
    assert mode in ("neurocuda_loihi_sim", "lava_loihi2_sim", "lava_loihi2_hw")
    assert "no hardware execution is validated here" in nc.list_backends()["loihi2_hw"]


# ----------------------------------------------------------------------------------------------- FPGA export report
def test_fpga_c_model_never_claims_verification():
    empty = fpga_pipeline._run_c_simulation({}, T=8)
    assert empty["verified"] is False and empty["spikes_observed"] is False
    res = fpga_pipeline._run_c_simulation({"n0": {}, "n1": {}}, T=16)
    assert res["verified"] is False and isinstance(res["spikes_observed"], bool)
    assert "Loihi" not in res["precision"] and "Q8.8" in res["precision"]


def test_fpga_report_keys_are_preserved_and_labelled(capsys):
    report = fpga_pipeline.run_fpga_validation(T=4)
    sim = report["simulation"]
    assert "error" not in sim, sim
    for key in ("method", "timesteps", "active_neurons", "total_spikes", "verified"):
        assert key in sim
    assert sim["verified"] is False and sim["equivalence_checked"] is False and isinstance(sim["spikes_observed"], bool)
    assert "not verified" in sim["method"] and "bit-equivalent" not in sim["method"]
    assert "files only" in report["pipeline"]
    text = capsys.readouterr().out
    assert "READY FOR SYNTHESIS" not in text and "VERIFIED" not in text


# ----------------------------------------------------------------------------------------------- NeuroBench
def test_neurobench_default_conversion_method_is_not_a_specific_method_claim():
    m = NeuroBenchReport()
    assert isinstance(m.conversion_method, str) and "percentile" not in m.conversion_method


# ----------------------------------------------------------------------------------------------- hub
def test_hub_entries_keep_their_keys_and_types_and_add_a_validation_status():
    assert len(hub.MODEL_REGISTRY) == 11
    for name, info in hub.MODEL_REGISTRY.items():
        assert info["status"] in ("production", "beta", "planned")               # catalogue labels preserved
        assert isinstance(info["hardware_validated"], str) and info["hardware_validated"].startswith("none (")
        assert info["validation_status"] in ("not validated (historical catalogue entry)", "not available (planned entry)")
        assert (info["status"] == "planned") == (info["validation_status"] == "not available (planned entry)")
        text = info["description"] + " " + info.get("note", "")
        assert not BANNED.search(text), (name, text)
        assert "ready for" not in text.lower()
    for row in hub.list():
        assert {"name", "task", "category", "status", "snn_accuracy", "gap", "params", "size", "tags"} <= set(row) and "validation_status" in row
    assert all("validation_status" in r for r in hub.search("vision"))


def test_flagship_is_only_a_defined_catalogue_label():
    flagged = [n for n, i in hub.MODEL_REGISTRY.items() if "flagship" in i["tags"]]
    assert flagged == ["neurocuda/cnn-nmnist-snn"]
    assert "no claim about quality" in hub.CATALOGUE_LABELS["tags"]["flagship"]
    assert set(hub.CATALOGUE_LABELS["status"]) == {"production", "beta", "planned"}
    assert all("not a validation" in v or "not a validation statement" in v or "placeholder" in v for v in hub.CATALOGUE_LABELS["status"].values())
