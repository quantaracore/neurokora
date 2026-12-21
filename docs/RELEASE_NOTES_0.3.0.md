# Release notes: 0.3.0rc4 (release candidate of 0.3.0)

Neurokora was formerly NeuroCUDA. This is an alpha release of experimental research software. Nothing here is a validated benchmark, and no hardware
validation result, hardware performance figure or energy figure is published.

## Changes since 0.3.0rc3
0.3.0rc3 was a version in the repository only; no file of it was uploaded to a package index. 0.3.0rc4 changes notices, one helper and the hub registry:
- **Notices.** `LICENSE` reads `Copyright (c) 2026 Krishna Varma` and `NOTICE` no longer carries the draft designation. Neurokora is an open-source project of QuantaraCore Technologies LLP, maintained by Krishna Varma.
  The notices state the author's copyright line and make no statement about a transfer of copyright. They say that parts of the code were written with AI coding assistants (Claude, Cursor), and they cite the QCFS paper (Bu et al., ICLR 2022).
- **Straight-through floor.** The floor with an identity gradient that the QCFS activations use was re-implemented independently from a written specification (`neurokora/_straight_through.py`; process and limits in `docs/PROVENANCE_QCFS.md`).
  Forward and backward results are bit-identical to rc3 for both activation classes (values, signed zeros, infinities, NaN, gradients of the input and of the threshold, three optimiser steps of a CIFAR ResNet). The operation order and the threshold handling are unchanged.
  The names `neurokora.models.GradFloor` and `neurokora.models.myfloor` no longer exist; they were not documented API, and no state dict or pickled model refers to them (checked by saving and loading in both directions).
- **Hub registry.** The historical accuracy, gap, sparsity, energy and episode-outcome figures were removed from the shipped registry. Names, tasks, shapes, descriptions and evidence-status labels are unchanged. The `snn_accuracy` and `gap` keys of `hub.list()` and `hub.search()` remain for compatibility and hold "not published" (or "planned") and `None`; `metrics_status` is "not published".
- Both distributions are 0.3.0rc4; `neurocuda` requires `neurokora>=0.3.0rc4,<0.4`.

## Earlier: 0.3.0rc2 to 0.3.0rc3 (repository versions)
@RC2@@ was a version in the repository only; no file of it was uploaded to a package index. 0.3.0rc3 changes documentation and metadata, not behaviour:
the `lava` extra is now documented as installing only the `nir` packages (the Lava SDK needs Python <3.11 and is not installed, so `loihi2_lava` and `loihi2_hw` use the simulator fallback);
installation instructions no longer describe the state of a package index and use explicit pre-release commands; the documented content of the `all` extra now includes `safetensors`
and is checked against `pyproject.toml` by a test; the consequence of `requires-python >=3.12` for people on Python 3.10 or 3.11 is documented; and the unused constant `_HF_NAMESPACE` was removed from `neurokora.hub`.
The `neurocuda` compatibility distribution now requires `neurokora>=0.3.0rc3,<0.4`.

## What changed
**Naming and package layout.** The implementation now lives in the **`neurokora`** package and is published as the distribution `neurokora`; it works on its own.
An optional second distribution, **`neurocuda`** 0.3.0rc4, contains one small file and nothing else. With it installed, `import neurocuda` returns the very same module object as
`import neurokora`, `neurocuda.<x>` is `neurokora.<x>`, classes and `isinstance` checks are identical, and `finetune()` and `verify()` stay callable. The two distributions never install the
same file (checked on the wheel `RECORD` files and on installed environments), and no `.pth` or other start-up hook is used. With the compatibility package installed `neurocuda.__name__` is `"neurokora"`.
Importing `neurokora` while an older independent `neurocuda` (0.2.x) is installed prints a `UserWarning`, because `import neurocuda` would then load that old code. Upgrade, uninstall and
recovery instructions: [MIGRATION.md](MIGRATION.md).

**Serialization.** Models, pickles and `state_dict`s written by this release record `neurokora.*` module paths and load with `neurokora` alone. Files written by `neurocuda` 0.2.0 reference a top-level module
`models`; for files you created yourself they load inside `with neurokora.legacy.trusted_legacy_modules():` (migration guide, section 4).

**Packaging and dependencies.** Core dependencies: `torch>=2.14.0`, `numpy>=1.26.0`, `snntorch>=0.9.0` (the 0.2.0 release on PyPI omitted `snntorch` and failed at import on a plain install).
`neurobench` (its NOTICE lists a non-commercial component) and `tonic` (GPL-3.0) are separate extras and are **not** part of `all`. The `hub` extra now includes `safetensors`.
Project URLs point to `github.com/quantaracore/neurokora`. **Python >=3.12 is required** (`requires-python`, both distributions); versions 3.10 and 3.11 are not supported. Only Python 3.12 on Windows (CPU) has been validated, and only 3.12 is listed in the classifiers;
3.13 and later are allowed by the metadata but untested. Broader Python and platform support will be added after it is validated.
**Consequence for 0.2.0 users:** on Python 3.10 or 3.11, `pip install -U neurocuda` finds no compatible 0.3.x and silently stays on 0.2.0 (also on 3.12 while only pre-releases of 0.3 exist).

**Hub loading is offline by default.** `hub.load()` no longer contacts Hugging Face unless `allow_download=True` (`use_hf=True` remains an explicit opt-in and raises a `DeprecationWarning`).
A download needs a registry entry that pins the repository, a plain `.safetensors` file name, a 40-character commit hash and a SHA-256; it is refused before any network access if any of these is
missing or malformed, and pickle containers are never downloaded. The checksum is verified before the file is opened, the verified file is installed in a per-user cache by an atomic rename and re-verified on every load,
state dicts load strictly, `HF_TOKEN` and `HUGGINGFACE_TOKEN` are no longer forwarded (pass `token=`), and nothing is written next to the installed package. **No registry entry pins a source yet, so every
download is refused.** Load weights you generated yourself with `weights_path=`. The registry publishes no accuracy, sparsity or energy figure (historical figures were removed in 0.3.0rc4) and carries
`metrics_status = "not published"`.

**Windows consoles.** Human-readable console output is ASCII-safe; `convert(verbose=True)` no longer raises `UnicodeEncodeError` on a cp1252 console. Generated-script success markers and
`INRC_LOIHI` handling are unchanged.

**Claims corrected.** Docstrings, comments, console text and returned metadata no longer state unsupported performance or validation results (see below).

## Tested combinations
Python 3.12.14, Windows 11, CPU only. The full public test suite, run against the installed 0.3.0rc4 wheel, with these versions. **Measured** (all three rows were run for this release):
| torch | numpy | snntorch | Result |
|---|---|---|---|
| 2.14.0 (the minimum) | 1.26.4 | 0.9.0 (installs `nir` 1.0.8) | 521 passed, 5 skipped |
| 2.16.0 | 2.5.5 | 1.0.0 | 514 passed, 12 skipped |
| 2.13.0 (not supported) | 2.5.5 | 1.0.0 | 513 passed, 12 skipped, **1 failed**: the QCFS gradient test (`pip check` reports the unmet `torch>=2.14.0`) |

The skips are tests that need CUDA (2), the private release manifest (2), symbolic-link privileges (1) or the optional `nir` package (7, only in environments without it). **Not tested (no measurement exists for them):** Python 3.13 and later (allowed by `requires-python>=3.12`); Linux, macOS; CUDA builds; the `lava`, `neurobench`, `tonic`, `rl` and `data` extras;
installation from a package index; torch 2.15.0 and torch 2.3 to 2.12 with this release (the 2.15.0 row of the rc2 table was not re-run for rc3 or rc4). The install and upgrade statements in MIGRATION.md were re-run for rc4 on the locally built wheels and the real 0.2.0 wheel.

## QCFS gradient difference between PyTorch versions (reproducibility)
`torch.clamp` passes the gradient at its bounds up to PyTorch 2.13 and does not from 2.14. In the QCFS activation, inputs that quantise to level 0 or to the top level reach the clamp exactly at a bound,
so their gradient, and the gradient of the threshold, differ between the two ranges. Forward values are identical on every version. In a 100-step toy run (a Linear-QCFS-Linear network on synthetic data, fixed seed) the final loss was
0.695 on PyTorch 2.2.0 and 2.13.0 and 0.726 on 2.14.0. The test `test_qcfs_activation_has_straight_through_gradient` asserts the 2.14 behaviour and is kept strict; that is why the minimum is `torch>=2.14.0`.
**Implication:** QCFS training run on PyTorch up to 2.13 may not reproduce on 2.14 or later, and the other way round. The effect on a real converted model's accuracy was **not measured**. Record the PyTorch version with every result
(`neurokora.evaluation.provenance()` does). Details: `NC-MIG-07B-3` QCFS investigation (observed behaviour; the PyTorch release notes were not consulted).

## API-visible changes (returned metadata)
Keys and value types are preserved; values and a few additive keys changed.
- **Backend descriptions** (`list_backends()` values): SpiNNaker, BrainScaleS-2, Loihi 2 (Lava) and Loihi 2 (hardware) entries now say that they are targets with experimental generators
  or a software fallback and are not validated here. `is_simulator` and `hardware_type` still describe the *target* and are unchanged.
- **Estimates**: `loihi` energy/benchmark and `spinnaker` benchmark dictionaries gain `estimate_basis`; the `hardware`/`device` strings say "Loihi-style simulator ... not Loihi 2 hardware".
  BrainScaleS-2 `latency_note` and `energy_note` say estimate / not measured; the last execution step no longer claims output "from real analog silicon".
- **FPGA export** (`export/fpga_pipeline`): **`simulation["verified"]` is now always `False`.** It used to be `True` when any spike occurred (and for an empty graph) although no equivalence
  check exists. The old meaning moved to the new key `spikes_observed`; `equivalence_checked` is `False`. `method` and `precision` no longer claim bit-equivalence or Loihi 2 precision;
  `pipeline` says files only.
- **NeuroBench**: the default `conversion_method` is "NeuroCUDA conversion (method not recorded)".
- **Hub**: every description and note was rewritten without unsupported claims; `hardware_validated` now reads "none (historical record lists: ...)"; every entry and `info()`/`list()`/`search()` row has
  `validation_status` and `metrics_status`; `status` values are unchanged and defined in `CATALOGUE_LABELS` (historical catalogue labels, not verification); `flagship` is a catalogue label only.
  `hub.load()` returns the new keys `integrity_verified`, `weights_source`, `defaulted_keys` and `metrics_note`.
- **Provenance records** (`evaluation.provenance()`) gain the key `neurokora` next to `neurocuda` (same value).

## Known limitations
- Experimental software; interfaces can change. Only the combinations in the table above were tested.
- The Loihi-style simulator is a software model with analytical energy estimates. Generated SpiNNaker and BrainScaleS-2 scripts are experimental and not equivalent to the converted model.
- Hub: no model can be downloaded until the maintainer pins reviewed files; the figures in the registry are historical and unverified.
- A neurokora import warns about an old independent `neurocuda`; a process that only imports the old `neurocuda` 0.2.0 cannot be warned.
- `neurocuda.__name__` is `"neurokora"` when the compatibility package is installed.
- The `lava` extra installs only the NIR packages; the Lava SDK is not installable with this release, so `loihi2_lava` and `loihi2_hw` run the software simulator.
- Hosted CI has never run; the workflow file in `.github/workflows` is untested.

## Upgrade and uninstall
See [MIGRATION.md](MIGRATION.md).
