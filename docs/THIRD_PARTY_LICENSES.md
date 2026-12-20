# Third-party licences (DRAFT)

Status: **draft for review.** Licences below are the ones the packages **declare in their PyPI metadata**
(read 2026-12-20). They are not legal conclusions. Items marked *verify* have no declared licence in that
metadata or need a primary-source check. Verification against primary sources is tracked privately; open items are listed in this file and in `DATASETS.md`.

## Core and optional dependencies

| Package | Declared licence | Used by | Extra |
|---|---|---|---|
| torch | Apache-2.0 and BSD-style (composite expression) | core | none (core) |
| numpy | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | core | none (core) |
| snntorch | MIT | core (imported at package load) | none (core) |
| nir, nirtorch | BSD (classifier) | NIR export/import | `nir` |
| neurobench | Apache-2.0 (repository LICENSE); its NOTICE lists a proprietary non-commercial component (see below) | NeuroBench reports | `neurobench` (**not in `all`**) |
| gymnasium | MIT | reinforcement-learning examples | `rl` |
| torchvision | BSD | dataset helpers, examples | `data` |
| huggingface_hub | Apache-2.0 | model hub loader | `hub` |
| pytest | MIT | tests | `dev` |

## NeuroBench (optional; not part of `all`)
Read from the NeuroBench repository on 2026-12-20 (release 2.4.0 was the latest listed): the repository licence is Apache-2.0. Its NOTICE file says
the optional pre-processing algorithm *Speech2Spikes* is distributed under a proprietary licence that permits use, copying and derivative works
for academic or non-commercial purposes only, and that some code derives from torchvision (BSD-3-Clause). This project does not import, bundle or
redistribute the NeuroBench package; the `neurobench` extra only lets you install it. If you use it commercially, read the NOTICE of the version you
install. This is a statement of what the source says, not legal advice or clearance.

## tonic (GPL-3.0-only) — separate optional use

`tonic` (event-camera datasets and transforms) declares **GPL-3.0-only**. Treatment:

- It is **not** a core dependency and is **not** part of the `all` extra.
- It is installed only by the dedicated extra `tonic` (`pip install "<package>[tonic]"`) or directly.
- In this repository it is imported only by two example scripts (`examples/prep_nmnist.py` and one further research script that is not in the public tree); no installable package module imports it.
- Someone who installs it and runs those examples is using a GPL-3.0 library in their own environment. This
  project does not redistribute it. Whether any redistribution of combined works (for example a container
  image that bundles both) triggers GPL obligations is **not assessed here** and needs counsel before such an
  image is published.

## Tools referenced but not bundled

| Tool | Declared licence | Note |
|---|---|---|
| sPyNNaker | Apache-2.0 | excerpts: see NOTICE |
| PyNN | CeCILL-2.1 | referenced by generated scripts |
| lava-nc | BSD-3-Clause and LGPL-2.1-or-later (dual declaration) | not a dependency; installed separately; Intel distribution terms not checked |

## Not covered by this draft

Docker base images, ROS 2 packages and Gazebo assets used by the container files; HuggingFace model weights
hosted outside this repository; datasets (see DATASETS.md).
