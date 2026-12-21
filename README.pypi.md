<p align="center">
  <img src="https://raw.githubusercontent.com/quantaracore/neurokora/master/assets/brand/neurokora-logo.png" alt="Neurokora" width="360">
</p>

# Neurokora

> **Neurokora was formerly NeuroCUDA.** The distribution and the package are now named `neurokora` (`import neurokora`). Code that still says `import neurocuda`
> keeps working if you also install the optional compatibility distribution `neurocuda` (`pip install neurocuda==0.3.0rc4`).

**Experimental research software.** A Python toolkit that converts trained PyTorch models to spiking neural networks (SNNs) and runs them on software
backends (GPU, CPU, and an in-house Loihi-style fixed-point simulator), plus experimental generators of deployment scripts for neuromorphic platforms.

> **Status: alpha, version 0.3.0rc4 (release candidate).** Interfaces can change without notice. Nothing here is a validated benchmark. **No hardware
> validation result, hardware performance figure or energy figure is published.**

## Install
Requires Python 3.12 or later; only Python 3.12 on Windows 11 (CPU) has been validated; requires `torch>=2.14.0`, `numpy>=1.26.0`, `snntorch>=0.9.0`. Install PyTorch first if you want the CPU-only build (`pip install torch --index-url https://download.pytorch.org/whl/cpu`).

```bash
pip install neurokora==0.3.0rc4        # a release candidate is a pre-release, so name the exact version; core dependencies: torch, numpy, snntorch
pip install "neurokora[nir]==0.3.0rc4"  # with NIR export/import
python -c "import neurokora; print(neurokora.__version__)"
```

Do not use `--pre`: it also allows pre-release versions of every dependency. These commands do not say whether a release is currently available on the index pip uses;
"No matching distribution" means it is not, or that your Python is older than 3.12. Both distributions require Python >=3.12: on Python 3.10 or 3.11 pip cannot install them, and
`pip install -U neurocuda` there keeps the existing 0.2.0 without an error.

**Coming from `neurocuda` 0.2.0?** It is an earlier, separate implementation, and the two distributions never share a file. To keep the old import name:
`pip install neurocuda==0.3.0rc4` (this replaces the 0.2.0 files and installs `neurokora`). If you only run `pip install neurokora`, an old 0.2.0 stays installed
and `import neurocuda` still loads the old code; `import neurokora` prints a warning about it. Full instructions, recovery steps and known limits:
https://github.com/quantaracore/neurokora/blob/master/docs/MIGRATION.md

## Quick start
This runs on random synthetic data. It shows the calls; it is **not** an experiment.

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

## Backend targets: capability is not validation
`nc.list_backends()` describes what a *target* is; it does not say this project has validated the target. The `cpu` and `gpu` backends are software
(unit-tested; CUDA paths not exercised without a GPU). `loihi` is a Loihi-style fixed-point simulator with an analytical energy estimate, not validated
against Lava or Loihi hardware. `loihi2_lava` and `loihi2_hw` fall back to that simulator without Lava; a fallback run is software simulation, not evidence of Lava or hardware execution. `spinnaker` and `brainscales2` generate
experimental scripts that are not equivalent to the converted model and are not validated here. Details: https://github.com/quantaracore/neurokora/blob/master/README.md

## Optional extras and licences
`nir` (NIR export/import, pulls `h5py`), `rl`, `data`, `hub` (also installs `safetensors`), `dev`. `lava` installs the same packages as `nir`; it does **not** install the Lava SDK,
which needs Python <3.11 and cannot be installed with this release (Python >=3.12), so `loihi2_lava` and `loihi2_hw` use the simulator fallback.
The `all` extra installs `nir`, `nirtorch`, `snntorch`, `gymnasium`, `torchvision`, `huggingface_hub` and `safetensors`. **`neurobench` and `tonic` are separate extras and are not in `all`**: the NeuroBench package's NOTICE
lists a non-commercial component, and `tonic` is GPL-3.0. See https://github.com/quantaracore/neurokora/blob/master/docs/THIRD_PARTY_LICENSES.md

## Known limitations
Windows with Python 3.12: console output is ASCII-safe from this release on. The `hub` module lists historical catalogue entries; no model cards or weights
ship with this package and loading weights from a remote hub is not recommended until it has been reviewed. Release notes and limitations: https://github.com/quantaracore/neurokora/blob/master/docs/RELEASE_NOTES_0.3.0.md

## Licence
MIT, see the LICENSE file in the distribution. Neurokora is an open-source project of QuantaraCore Technologies LLP, maintained by Krishna Varma.
Copyright notices are in the LICENSE and NOTICE files of the distribution.

Source and issues: https://github.com/quantaracore/neurokora
