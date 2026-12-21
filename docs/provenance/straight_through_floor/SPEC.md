# Specification: a straight-through floor for PyTorch

You are asked to implement ONE small function from this specification alone. This document and `test_spec.py` are everything you need.

## 1. Context (from the published method)

Bu, Fang, Ding, Dai, Yu, Huang, "Optimal ANN-SNN Conversion for High-accuracy and Ultra-low-latency Spiking Neural Networks", ICLR 2022
(the paper is the only external source this task relies on; you do not need to read it).

A quantisation-aware activation of the method is

    a(x) = lam * clip( floor(x * L / lam + 1/2) / L , 0 , 1 )

with a trainable threshold `lam` (a scalar, or one value per channel) and an integer number of levels `L`. The function `floor` has zero derivative
almost everywhere, so training needs a *straight-through estimator*: the forward pass computes `floor`, and the backward pass behaves as if the
function were the identity. The function below is that estimator and nothing else. It is used inside the activation, in more than one arrangement
of the surrounding operations (the arrangement is not your concern: the function must simply behave as specified).

## 2. What to deliver

A file `ste_floor.py` in the directory `work/` (next to `handoff/`) that defines

    def straight_through_floor(x: torch.Tensor) -> torch.Tensor: ...

Choose every other name, the structure and the mechanism yourself. Pure Python on top of PyTorch only; no other dependency; a short docstring that
states the forward/backward contract and cites the method by name (not by any code repository); type hints; no global state.
Also write `work/IMPLEMENTATION_LOG.md` as described in section 5.

## 3. Required behaviour

Let `f = straight_through_floor`.

**R1 Forward is exactly `torch.floor`.** `f(x)` equals `torch.floor(x)` bit for bit (including the sign of zero) for dtypes float16, bfloat16, float32 and
float64 and for any shape, including 0-d, empty, and non-contiguous tensors. In particular:
* negative inputs: `f(-0.3) = -1`, `f(-1.0) = -1`, `f(-1.5) = -2`;
* exact integers and exact half integers behave as `floor` does (no rounding to nearest, no tie rule);
* values one ulp below an integer give the integer below; one ulp above an integer give the integer;
* signed zero: `f(+0.0) = +0.0` and `f(-0.0) = -0.0` (the sign bit is kept); tiny negative numbers (including the smallest subnormal) give `-1.0`,
  tiny positive numbers give `+0.0`;
* large magnitudes (at or beyond 2^23 for float32, 2^52 for float64, up to the largest finite value) are returned unchanged;
* non-finite inputs: `+inf -> +inf`, `-inf -> -inf`, `nan -> nan` (propagated, no exception, no warning).

**R2 Backward is exactly the identity.** For every element, the gradient with respect to `x` equals the incoming gradient bit for bit. No masking,
scaling, clamping or zeroing, whatever the value of `x`: this includes negative, out-of-range, huge, `inf` and `nan` values of `x`, and incoming
gradients that are themselves `inf` or `nan` (they pass through unchanged).

**R3 Tensor properties.** The output has the dtype, shape and device of the input, is a new tensor (it does not share storage with the input), and the
input is never modified in place.

**R4 Autograd behaviour.** The function works (a) on leaf tensors that require grad, (b) on non-leaf tensors, (c) on tensors that do not require grad
(no error; the result does not require grad), (d) under `torch.no_grad()` (no graph is recorded), (e) with `backward()` and with `torch.autograd.grad`,
(f) several times in the same graph, (g) with `retain_graph=True` and a second backward call. Double differentiation is not required.

**R5 Threshold gradient is preserved.** When the function is used inside the activation of section 1 with a tensor `lam` that requires grad
(scalar, or per-channel and broadcast), the gradient of the result with respect to `lam` and to `x` is exactly what you get if the floor is treated as
the identity in the backward pass: bit-equal to the same computation in which the estimator is spelled differently (see `test_spec.py`, which compares
with a reference spelled with `detach`). The forward value of the whole activation is bit-equal to the same activation computed with plain
`torch.floor`. This must hold for both arrangements covered by the tests (floor first then clip, and clip first then floor).

**R6 No side effects.** No printing, no warnings, no global or cached state, no environment access; thread safe.

## 4. How you are checked

`test_spec.py` imports `ste_floor` from the directory given in the environment variable `STE_DIR` (default: `../work`). Run it with the Python
interpreter you were given (`venv\Scripts\python.exe -m pytest handoff\test_spec.py -q`). All tests must pass. The tests are the executable form of
section 3; do not edit them. If you believe a test contradicts this specification, say so in the log and stop at that point instead of editing it.

## 5. Process requirements (this is a documented independent implementation)

Rules:
1. Work only inside the directory that contains `handoff/` and `work/` (call it the task directory), and use only the interpreter in its `venv/`.
   Do not open, list, search or import anything outside it (not other project folders, not other virtual environments, not any repository).
2. Do not use the web to look for implementations, code snippets, repositories or forum answers of any kind. You may read the official PyTorch
   documentation (pytorch.org / docs.pytorch.org) for the API of `torch`, `torch.autograd` and `torch.Tensor`.
3. Do not import any package other than `torch` in `ste_floor.py`.
4. Do not copy code from memory of any specific project. If, while working, you recognise your solution as being the same as code you remember from a
   specific project, write that in the log and choose a different but correct formulation (several correct mechanisms exist).

`work/IMPLEMENTATION_LOG.md` must contain, in this order: (a) every file you opened and every directory you listed, with paths; (b) every command you
ran; (c) every URL you opened (or "none"); (d) the mechanisms you considered, which one you chose and why, and why you rejected the others;
(e) a statement of prior familiarity: whether this idiom is familiar to you from any public code and, if so, what you did about it; (f) the final test
output (the summary line); (g) any limitation you know of.
