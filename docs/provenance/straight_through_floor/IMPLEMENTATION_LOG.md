# IMPLEMENTATION_LOG — straight_through_floor

Task directory (TASK): `<task directory>`

## (a) Files opened and directories listed

Files I opened (read) myself:
1. `<task directory>\handoff\SPEC.md`
2. `<task directory>\handoff\test_spec.py`

Files I created (written, not read back):
3. `<task directory>\work\ste_floor.py`
4. `<task directory>\work\IMPLEMENTATION_LOG.md` (this file)

Directories I listed: none. I never ran a directory listing or a file search.

Implicit file access that I did not perform myself: when I ran the command in (b), the venv's Python
interpreter and pytest loaded their own packages (torch, pytest and their dependencies) from
`TASK\venv\Lib\site-packages`, and `test_spec.py` imported `ste_floor` from `TASK\work`. Python may also
have written `__pycache__` folders under `TASK\work` and/or `TASK\handoff`. I did not open any of these
by hand. Nothing outside TASK was opened by me.

## (b) Commands run

1. `<task directory>\venv\Scripts\python.exe -m pytest <task directory>\handoff\test_spec.py -q -p no:cacheprovider`
   (run once, after writing `ste_floor.py`; it passed on the first run, so no second run was needed).

No other commands were run. No `STE_DIR` environment variable was set (default `../work` was used).

## (c) URLs opened

None. I did not use the web, not even the official PyTorch documentation.

## (d) Mechanisms considered

1. **Custom `torch.autograd.Function`** (forward = `torch.floor(x)`, backward = return the incoming gradient).
   CHOSEN. Forward is literally `torch.floor`, so R1 (bit-exact including signed zero, subnormals, large
   magnitudes, inf/nan, all four dtypes, empty/0-d/non-contiguous) holds by construction. Backward returns
   `grad_output` untouched, so R2 holds bit for bit, including inf/nan gradients and values of `x`.
   `Function.apply` also gives the required autograd behaviour for free: no graph under `torch.no_grad()`,
   no `requires_grad` when the input has none, working on leaf and non-leaf tensors, repeated use,
   `retain_graph`. `torch.floor` allocates a new output, so R3 holds. Because the node touches only `x`,
   gradients to `lam` through the surrounding arithmetic are produced by ordinary autograd (R5).
2. **`x + (torch.floor(x) - x).detach()`** (the "detach trick"). Rejected: the forward value is
   `x + (floor(x) - x)` in floating point, which is not guaranteed to equal `floor(x)` bit for bit
   (rounding for large or low-precision values, the sign of zero, and `inf - inf = nan` for infinite inputs).
   That form is also what `test_spec.py` uses as its reference, so using it would make the R5 comparison
   trivially circular rather than independent.
3. **`torch.where`/masking or arithmetic composition** (e.g. build the output from `x.detach()` and a
   gradient-carrying zero such as `floor(x).detach() + 0 * x`). Rejected: `0 * x` is `nan` for `inf`/`nan`
   inputs and flips the sign of zero, which breaks R1; its backward also multiplies the gradient by 0,
   not by 1.
4. **`Tensor.register_hook` on a detached floor result / re-attaching the graph by hand.** Rejected as more
   fragile: it needs an extra graph node and mutation of tensor state and has awkward behaviour under
   `no_grad`, with non-differentiable inputs and with the "no global state" requirement (R6).
5. **`torch.library.custom_op` / `register_autograd`.** Rejected as unnecessary machinery for a one-op
   function; `autograd.Function` is the simpler documented mechanism.

## (e) Prior familiarity

Yes: the idea of a straight-through estimator for a rounding/floor operation, and the custom
`torch.autograd.Function` with an identity backward, are generic and widely known idioms (PyTorch's
"Extending torch.autograd" pattern; the detach trick is also generic). I do not recall any specific
project's code for this function and did not reproduce any, and I did not look anything up. The solution
is the textbook two-method `Function`; I wrote the names (`_StraightThroughFloor`,
`straight_through_floor`), the docstrings and comments myself. Since I cannot rule out that a generic
idiom this simple resembles public code, I record that here for the reviewer; no specific project was
recognised, so rule 4 of SPEC section 5 (choose a different formulation) was not triggered.

## (f) Final test output

```
58 passed, 1 warning in 5.65s
```

The one warning is `UserWarning: Failed to initialize NumPy: No module named 'numpy'`, emitted by torch
itself when it is imported (`torch/_subclasses/functional_tensor.py:376`). The venv intentionally contains
only torch and pytest. It is emitted at import time, not by `straight_through_floor`;
`test_no_prints_and_no_warnings` passes.

## (g) Known limitations

- Double differentiation (differentiating through the backward) is not required and was not tested. The
  backward returns the incoming tensor as-is, so differentiating through it would behave as an identity,
  but this is untested.
- Forward-mode AD (`torch.func.jvp` / functorch transforms such as `vmap` over this `Function`) was not
  tested; `Function` without `setup_context`/`jvp`/`vmap` definitions may not support those transforms.
- `backward` returns the very same tensor object as the incoming gradient (no copy); a caller that mutates
  the returned gradient in place would also mutate the upstream one. Standard autograd behaviour.
- Only CPU was available in this environment; the CUDA path was not tested (it relies on `torch.floor`).
- Integer and complex dtypes were not tested (the specification covers floating dtypes only). `torch.floor`
  on integer tensors returns them as is; a floating input is assumed for the gradient contract.
- No test was run on a numpy-enabled environment (torch emits the harmless NumPy warning noted above).
