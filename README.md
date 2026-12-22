<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/neurokora-logo-on-white.png">
    <img src="assets/brand/neurokora-logo.png" alt="Neurokora" width="360">
  </picture>
</p>

# Neurokora

> **Neurokora was formerly NeuroCUDA.** The repository is `quantaracore/neurokora`, the distribution is `neurokora` and the package is imported as `neurokora`.
> Code that still says `import neurocuda` keeps working if you also install the optional compatibility distribution `neurocuda` (see below). Coming from
> `neurocuda` 0.2.0? Read [docs/MIGRATION.md](docs/MIGRATION.md) before upgrading.

**Experimental research software.** A Python toolkit that converts trained PyTorch models to spiking neural networks (SNNs) and runs
them on software backends (GPU, CPU, and an in-house Loihi-style fixed-point simulator), plus experimental generators of
deployment scripts for neuromorphic platforms.

> **Status: alpha, release candidate 0.3.0rc4 (`pyproject.toml`).** Interfaces can change without notice. Nothing in this repository is a
> validated benchmark. **No hardware validation result, hardware performance figure or energy figure is published here.** Read
> [Backend targets](#backend-targets-capability-is-not-validation) before drawing any conclusion about hardware.

> **Known issues in 0.3.0rc4 and 0.2.0.** Some accuracy and sparsity helpers return wrong numbers. In 0.3.0rc4, `run()` and
> `compile(validate=True)` on the `spinnaker` target can send your model's weights to an outside service. Read [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)
> before you use either version.

## Contents
[Installation](#installation) · [Quick start](#quick-start) · [Backend targets](#backend-targets-capability-is-not-validation) · [Optional extras and licences](#optional-extras-and-licences) · [Examples](#examples) · [Tests](#tests) · [Layout](#repository-layout) · [Known limitations](#known-limitations) · [Documents](#documents) · [Licence](#licence)

## Installation
Requires Python 3.12 or later; only Python 3.12 on Windows 11 (CPU) has been validated, and other Python versions and platforms are not tested. Dependencies: `torch>=2.14.0`, `numpy>=1.26.0` and `snntorch>=0.9.0`. From a clone of this repository (CPU-only PyTorch is enough):

```bash
git clone https://github.com/quantaracore/neurokora.git
cd neurokora
python -m venv .venv            # then activate it
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[nir,dev]"
python -c "import neurokora; print(sorted(neurokora.list_backends()))"
```

### Installing a pre-release from a package index
Version 0.3.0rc4 is a pre-release, and pip skips pre-releases unless you ask for them, so name the exact version:

```bash
pip install neurokora==0.3.0rc4                 # the implementation; works alone
pip install "neurokora[nir]==0.3.0rc4"          # with NIR export/import
pip install neurocuda==0.3.0rc4                 # optional: only if existing code still says "import neurocuda"
```

Do not use `--pre`: it also allows pre-release versions of every dependency. These commands describe how to install; they do not say where, or whether, a release is currently
available. If pip answers "No matching distribution", that version is not on the index pip is using, or your Python is older than 3.12: install from a clone as shown above.

Two distributions exist, and they never share a file: **`neurokora`** (the implementation, works alone) and the optional **`neurocuda`** compatibility distribution, which only makes
`import neurocuda` return the `neurokora` module. The old `neurocuda` 0.2.0 on PyPI is a different, earlier implementation (see [docs/MIGRATION.md](docs/MIGRATION.md)).

The only core dependencies are `torch`, `numpy` and `snntorch`. **Do not install `neurocuda` 0.2.0 from PyPI** (a plain `pip install neurocuda` selects it): that release
predates this source tree, lacks modules described here, and its metadata is incomplete. Use the source installation or the pinned 0.3.0rc4 commands above.

**Python 3.10 and 3.11.** Both distributions declare `Requires-Python >=3.12`. On Python 3.10 or 3.11 pip cannot install them, and `pip install -U neurocuda` there finds no newer
compatible release, so it keeps the existing 0.2.0 without any error. Upgrade Python first, or stay on 0.2.0.

## Quick start
This runs on random synthetic data. It shows the calls; it is **not** an experiment and the numbers it could print mean nothing.

```python
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import neurokora as nc

torch.manual_seed(0)
ann = nn.Sequential(nn.Flatten(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 4))
x, y = torch.rand(256, 1, 8, 8), torch.randint(0, 4, (256,))
loader = DataLoader(TensorDataset(x, y), batch_size=64)

snn, stats = nc.convert(ann, loader, qcfs_epochs=1, if_epochs=1, verbose=False)   # ANN -> SNN (calibration data only)
result = nc.compile(snn, target="cpu")                                            # pick a backend
out = result["backend"].run(result["compiled_model"], x[:8])                     # tensor of shape (8, 4)
```

Other public functions: `nc.measure_sparsity`, `nc.to_nir` (experimental dict-based graph export), `nc.verify`, `nc.finetune`,
`nc.list_backends`. `convert()` takes the model and a calibration/training loader positionally; test data is deliberately not a parameter.
Select with a validation split, measure the test set once at the end (see `neurokora.evaluation`).

## Backend targets: capability is not validation
`nc.list_backends()` describes what a *target* is. It does not say that this repository has validated the target.

| Name(s) | What it is | Validation status in this repository |
|---|---|---|
| `cpu` | Pure PyTorch CPU inference | unit-tested software |
| `gpu`, `simulator` | snnTorch inference on a GPU (CUDA) | unit-tested software; the CUDA paths were not exercised (no GPU was used) |
| `loihi`, `loihi3` | Loihi-style fixed-point simulator (8-bit weights, 24-bit membrane) with an analytical energy estimate. `loihi3` is a legacy spelling kept for compatibility: **there is no Loihi 3** | software only; **not validated against Lava or Loihi hardware**; the energy estimate is a model, not a measurement |
| `loihi2_lava`, `loihi2_hw` | Import through Lava when the Lava SDK is installed; **without Lava they fall back to the Loihi-style simulator** | no Lava or Loihi 2 execution is demonstrated here; the `loihi2_hw` name does not mean hardware was used. A fallback run is software simulation and is not evidence of Lava or hardware execution |
| `spinnaker`, `spinnaker1` | Generator of a PyNN script for SpiNNaker-1 (target is physical silicon) | generated scripts are **not functionally equivalent** to the converted model and are not validated here |
| `brainscales2`, `brainscales`, `bss2` | Generator of a script for BrainScaleS-2 (target is physical silicon) | not validated here; known unsubstituted placeholders |

`is_simulator` and `hardware_type` in `list_backends()` describe the target, not whether a hardware run took place.

## Optional extras and licences
`pip install -e ".[EXTRA]"`. The `all` extra installs `nir`, `nirtorch`, `snntorch`, `gymnasium`, `torchvision`, `huggingface_hub` and `safetensors`. It does not install `neurobench`, `tonic` or the Lava SDK.

| Extra | Purpose | Licence note |
|---|---|---|
| `nir` | NIR export/import (`nir`, `nirtorch`; needs `h5py`) | |
| `lava` | installs the same packages as `nir`; it does **not** install the Lava SDK, which needs Python <3.11 and cannot be installed with this release (Python >=3.12), so `loihi2_lava` and `loihi2_hw` use the simulator fallback | |
| `rl`, `data`, `hub` | Gymnasium, torchvision, Hugging Face Hub downloads (`hub` also installs `safetensors`) | |
| `neurobench` | NeuroBench reporting | **Not in `all`.** The NeuroBench package is Apache-2.0, but its NOTICE lists an optional pre-processing component under a proprietary, non-commercial (academic) licence. This project does not import or redistribute it. Check before commercial use. |
| `tonic` | event-camera datasets (used by `examples/prep_nmnist.py`) | **Not in `all`.** `tonic` is GPL-3.0; installing it is your choice. |
| `dev` | pytest | |

Details and sources: [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md), [DATASETS.md](DATASETS.md). No dataset, trained weight or model card is
redistributed here.

## Examples
`examples/` holds eight research scripts. They need datasets or packages you obtain yourself, several train models for a long time, and **none is run by the tests**.
They import `models.py` at the repository root, a compatibility shim that re-exports `neurokora.models`.
`demo_a_multiseed.py` (N-MNIST conversion), `demo_b_conversion.py` and `_v2`–`_v4` (CartPole), `debug_cartpole_gap.py`, `test_converter_5d.py`, `prep_nmnist.py` (needs `tonic`).
The accuracy figures these scripts print are not validated results.

## Tests
```bash
python -m pytest tests/ -ra
```
Synthetic data, CPU only, no network, nothing is trained for a result. Checked so far: Windows 11 with Python 3.12 on CPU. Linux, macOS, GPUs and Python versions other than 3.12 have not
been checked. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Repository layout
`neurokora/` package (converter, temporal semantics, evaluation helpers, backends, NIR bridge, a small model registry `hub.py`) ·
`packaging/legacy-neurocuda/` the optional `neurocuda` compatibility distribution (one file) · `tests/` · `examples/` · `models.py` shim · `scripts/ci/` release and privacy guards ·
`docs/` · `results/LEDGER.md`.

## Known limitations
- Converted-model accuracy depends on the model and data; no accuracy claim is made here.
- The Loihi-style simulator is a software model; the energy estimate is analytical.
- Generated SpiNNaker and BrainScaleS-2 scripts are experimental and not equivalent to the converted model.
- `hub.py` lists historical model entries; their model cards and weights are **not** in this repository and the entries are not validated benchmarks.
- With the compatibility distribution installed, `neurocuda.__name__` is `"neurokora"` (the two names are one module). Models saved by this release record `neurokora.*` paths.
- QCFS training gradients differ between PyTorch up to 2.13 and 2.14 or later (`torch.clamp` at its bounds); the release requires 2.14.0 or later. See docs/RELEASE_NOTES_0.3.0.md.
- `hub.load()` is offline by default. A download needs an explicit opt-in and a registry entry with a pinned commit and SHA-256; no entry has one yet, so downloads are refused.
  Model entries and their figures are historical and unverified.

## Documents
- [docs/EVIDENCE_STATUS.md](docs/EVIDENCE_STATUS.md) and [results/LEDGER.md](results/LEDGER.md): a ledger of claims made earlier in this project and what supports them. It is historical; records it names
  as "not in this public tree" are held privately. Read it as an audit of claims (verified, unverified, withdrawn), not as validated results.
- [DATASETS.md](DATASETS.md), [docs/THIRD_PARTY_LICENSES.md](docs/THIRD_PARTY_LICENSES.md): licence status (drafts; unresolved items are listed).
- [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md): confirmed defects in the published versions, and what to do about them.
- [docs/MIGRATION.md](docs/MIGRATION.md) (install, upgrade from `neurocuda`, uninstall, recovery) and [docs/RELEASE_NOTES_0.3.0.md](docs/RELEASE_NOTES_0.3.0.md) (changes, API-visible corrections, known limitations).
- [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence
MIT, see [LICENSE](LICENSE). Neurokora is an open-source project of QuantaraCore Technologies LLP, maintained by Krishna Varma. Copyright notices are in [LICENSE](LICENSE) and [NOTICE](NOTICE).
