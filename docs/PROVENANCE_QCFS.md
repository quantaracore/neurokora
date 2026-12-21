# How the QCFS code and its straight-through floor were written

This note records what is known about the origin of the QCFS code, what was done about one open question, and what cannot be established. It is a factual
record, not a legal opinion.

## The method
QCFS (quantisation, clip, floor, shift) is the method of Bu, Fang, Ding, Dai, Yu and Huang, "Optimal ANN-SNN Conversion for High-accuracy and
Ultra-low-latency Spiking Neural Networks", ICLR 2022. The authors also published a reference implementation (the repository `putshua/SNN_conversion_QCFS`).
That repository has no licence file or licence statement. No file of it is part of Neurokora.

## What the development history shows
* 2026-06-19: the first QCFS module was written from the formula of the paper and cites the authors' repository in its docstring. It used plain `torch.floor` (no gradient estimator).
* 2026-06-20: a straight-through floor was added together with the `QCFS` activation of `neurokora/models.py`, in a commit made with an AI coding assistant. The helper had the names
  `GradFloor` and `myfloor`; the same two names occur in the authors' repository. The development record does not show how the helper was written (no prompts or session logs from that day exist),
  and the maintainer cannot say either. Whether it was recalled from public code, written independently, or both, cannot be established.
* A comparison of all Python files of the authors' repository with the package found no other overlap that matters: the `QCFS` activation differs in structure (clip before floor, a guarded threshold, optional per-channel
  thresholds), and no code line of 28 or more characters is shared apart from common library idioms. The overlap was the helper and its two names (about ten lines).
* The history that contains the old helper is public and is not rewritten.

## What was done in 0.3.0rc4
The helper was re-implemented independently, from a specification, by a separate AI-assistant session that had not been shown the authors' repository or the previous helper:
* The specification (`docs/provenance/straight_through_floor/SPEC.md`) states only the contract: forward equals `torch.floor` bit for bit, backward is the identity, behaviour for all float dtypes, negative values, boundaries, signed zero,
  large magnitudes, non-finite values, and preservation of the threshold gradient inside the activation. It names no existing implementation. The executable tests
  (`test_spec_as_given.py`, now `tests/test_straight_through_floor.py`) were written from the contract, and were checked beforehand against a reference and against four deliberately wrong implementations that they rejected.
* The implementer worked in an empty directory with a virtual environment that contained only `torch` and `pytest`, and was instructed to read nothing else, to use no web search and to log every file, command and URL.
  Its log is `docs/provenance/straight_through_floor/IMPLEMENTATION_LOG.md` (only local directory paths were replaced by `<task directory>`). It reports that it opened the two handoff files only, ran one command, listed no directory and opened no URL.
* Result: `neurokora/_straight_through.py` (names, comments and docstring chosen by the implementer; the file is the implementer's file byte for byte). All 58 specification tests passed on the first run.
* The two activation classes call the new helper with the same operation order and the same threshold handling as before. Checks against 0.3.0rc3 are bit-identical (see the release notes).

## Limits of this record
* The isolation was enforced by instructions and a restricted environment inside the same tooling, not by a technical barrier; the facts above are the implementer's report plus the unchanged handoff files.
* The implementer is an AI system of the same kind as the one that wrote the earlier code, so prior exposure to public code during its training cannot be excluded. It reports that it recognised no specific project.
* The mechanism is the standard one: a custom autograd function that returns `torch.floor` in the forward pass and the incoming gradient in the backward pass. Any correct implementation has this shape, so the new helper resembles
  the old one in structure; the identifiers, comments and documentation differ. The alternatives that avoid the shape (for example `x + (floor(x) - x).detach()`) are not bit-exact and were rejected.
* The rest of `neurokora/qcfs.py` and `neurokora/models.py` was written with AI coding assistants; its origin is as documented in `NOTICE`.
