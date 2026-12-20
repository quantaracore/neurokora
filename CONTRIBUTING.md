# Contributing

Thank you for looking at this project. It is a compiler/tooling project; it does not aim to beat published accuracy numbers.

## Install from source
Python 3.10, 3.11 or 3.12.

    python -m venv .venv
    # activate it, then
    python -m pip install --upgrade pip
    python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # CPU-only is enough
    python -m pip install -e ".[nir,dev]"

Optional extras: `lava`, `neurobench`, `rl`, `data`, `hub`, `tonic`. Check `docs/THIRD_PARTY_LICENSES.md` before installing an
extra: `tonic` is GPL-3.0 and is not part of `all`, and the `neurobench` package ships a notice with a non-commercial component.

## Run the tests
    python -m pytest tests/ -ra

The tests use synthetic data, run on CPU, need no network and train nothing. Please keep it that way: no test may download a
dataset, use a GPU, or contact a hardware service.

## Platforms checked
The engineering tests were run on Windows 11 with Python 3.12 (CPU). Linux and Python 3.10/3.11 have not been checked yet;
please report what you see. Windows needs no special privileges for this test set. Known issue: on Windows one test
(`test_no_repository_caller_passes_test_data_to_convert`) fails because the test compares a path written with backslashes against a
forward-slash string; the library is not involved, and the test has not been changed yet.

## Ground rules
- **Claims need evidence.** Describe what a change was tested with. Label hardware precisely: a simulator is a simulator.
  Do not describe a failed run as a finding; a failure of a published method usually means a bug.
- **No private material.** No hardware job numbers, internal addresses, private storage names, access tokens, personal
  paths or unreleased results in code, tests, docs, commit messages or branch names.
- Run the guards before you open a pull request:

      python scripts/ci/check_public_tree.py --root .
      python scripts/ci/scan_credentials.py --root .

- Datasets and trained weights are not redistributed here (see `DATASETS.md`).
- Contributions are accepted under the project licence (MIT, see `LICENSE`). Copyright holder and contact details are under
  review (see `NOTICE`); this file will name a contact when one is decided.
