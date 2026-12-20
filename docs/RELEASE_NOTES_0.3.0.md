# Release notes: 0.3.0rc1 (release candidate of 0.3.0)

Neurokora was formerly NeuroCUDA. This is an alpha release of experimental research software. Nothing here is a validated benchmark, and no hardware
validation result, hardware performance figure or energy figure is published.

## What changed
**Naming (Phase 1 of the rename).** The distribution is named `neurokora`. Both `import neurokora` and `import neurocuda` work and are the *same module*: classes,
functions and submodules are identical objects, `isinstance` checks and pickles behave the same under both names, and no warning is raised. The code still lives in the
`neurocuda` package; `neurokora.__name__` therefore reports `neurocuda`. A later release will move the code and keep `neurocuda` as the alias. A metadata-only
distribution named `neurocuda` is prepared for the transition (it contains no code and depends on `neurokora`).

**Packaging.** Core dependencies are `torch`, `numpy` and `snntorch` (the old `neurocuda` 0.2.0 on PyPI omitted `snntorch` and failed at import on a plain install).
`neurobench` (its NOTICE lists a non-commercial component) and `tonic` (GPL-3.0) are separate extras and are **not** part of `all`. Project URLs point to
`github.com/quantaracore/neurokora`.

**Windows consoles.** Human-readable console output is ASCII-safe; `convert(verbose=True)` no longer raises `UnicodeEncodeError` on a cp1252 console. Generated-script
success markers and environment variables are unchanged.

**Claims corrected.** Docstrings, comments, console text and returned metadata no longer state unsupported performance or validation results (see below).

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
- **Hub**: every description and note was rewritten without unsupported claims; `hardware_validated` now reads "none (historical record lists: ...)"; every entry and `list()`/`search()` row has
  `validation_status`; `status` values are unchanged and defined in `CATALOGUE_LABELS` (historical catalogue labels, not verification); `flagship` is a catalogue label only. Accuracy, gap and
  sparsity numbers are historical records and are not validated benchmarks.

## Known limitations
- Experimental software; interfaces can change. Verified so far: Python 3.12 on Windows 11 (CPU). **Not verified:** Linux, macOS, Python 3.10 and 3.11, GPU/CUDA paths, the `lava` and
  `neurobench` extras.
- **Dependency minimums are not what the metadata says.** `torch>=2.0.0` and `numpy>=1.24.0` cannot be installed on Python 3.12, and every tested `torch` from 2.2.0 to 2.13.0 fails the QCFS
  straight-through gradient test (so conversion fine-tuning may behave differently); `torch` 2.14.0 to 2.16.0 pass it. Full suites were run only with `torch` 2.16.0. See the migration guide, section 8.
- The Loihi-style simulator is a software model with analytical energy estimates. Generated SpiNNaker and BrainScaleS-2 scripts are experimental and not equivalent to the converted model.
- **Hub:** `nc.hub.load()` downloads weights by default from a personal Hugging Face namespace, without revision pinning or checksum verification, loads with `strict=False`, and writes into the
  package directory. Do not load remote weights until this is reviewed and fixed; load only checkpoints you created yourself.
- `neurokora.__name__` reports `neurocuda` (one module, two names).
- Upgrading over an existing `neurocuda` 0.2.0 needs the steps in the migration guide; installing over it without uninstalling first can damage the installation.

## Upgrade and uninstall
See [MIGRATION.md](MIGRATION.md).
