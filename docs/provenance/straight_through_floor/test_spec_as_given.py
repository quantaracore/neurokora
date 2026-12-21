"""Executable form of SPEC.md section 3. Do not edit."""
import importlib
import math
import os
import pathlib
import sys

import pytest
import torch

STE_DIR = os.environ.get("STE_DIR") or str(pathlib.Path(__file__).resolve().parent.parent / "work")
sys.path.insert(0, STE_DIR)
f = importlib.import_module("ste_floor").straight_through_floor

FLOATS = [torch.float16, torch.bfloat16, torch.float32, torch.float64]


def same_bits(a, b):
    """Equal values, same dtype and the same sign bit everywhere (nan matches nan)."""
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    both_nan = torch.isnan(a) & torch.isnan(b)
    return bool((((a == b) | both_nan) & (torch.signbit(a) == torch.signbit(b))).all())


def vectors(dtype):
    info = torch.finfo(dtype)
    base = [-3.5, -2.0, -1.5, -1.0, -0.5, -0.3, -0.0, 0.0, 0.3, 0.5, 1.0, 1.5, 2.0, 3.5, 7.0, 100.5]
    x = torch.tensor(base, dtype=dtype)
    ints = torch.tensor([-4.0, -1.0, 1.0, 2.0, 5.0], dtype=dtype)
    below = torch.nextafter(ints, torch.full_like(ints, -math.inf))
    above = torch.nextafter(ints, torch.full_like(ints, math.inf))
    tiny = torch.tensor([info.tiny, -info.tiny, info.smallest_normal, -info.smallest_normal, info.eps, -info.eps], dtype=dtype)
    sub = torch.nextafter(torch.zeros(1, dtype=dtype), torch.ones(1, dtype=dtype))
    nmant = {torch.float16: 10, torch.bfloat16: 7, torch.float32: 23, torch.float64: 52}[dtype]      # explicit mantissa bits
    big = torch.tensor([info.max, -info.max], dtype=dtype)
    huge = torch.tensor([2.0 ** nmant, -(2.0 ** nmant), 2.0 ** (nmant + 1) * 3, -(2.0 ** (nmant + 1)) * 3], dtype=dtype)
    nonfinite = torch.tensor([math.inf, -math.inf, math.nan], dtype=dtype)
    return torch.cat([x, ints, below, above, tiny, sub, -sub, big, huge, nonfinite])


@pytest.mark.parametrize("dtype", FLOATS)
def test_forward_equals_floor_bit_for_bit(dtype):
    x = vectors(dtype)
    assert same_bits(f(x), torch.floor(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_forward_on_random_values(dtype):
    g = torch.Generator().manual_seed(0)
    x = torch.randn(100_000, generator=g, dtype=dtype) * 40
    x[::7] = torch.round(x[::7])                       # many exact integers
    x[::11] = torch.round(x[::11] * 2) / 2             # many exact half integers
    assert same_bits(f(x), torch.floor(x))


def test_named_values():
    x = torch.tensor([-0.3, -1.0, -1.5, 0.3, 1.5, -0.0, 0.0], dtype=torch.float64)
    assert same_bits(f(x), torch.tensor([-1.0, -1.0, -2.0, 0.0, 1.0, -0.0, 0.0], dtype=torch.float64))
    assert same_bits(f(torch.tensor([math.nan, math.inf, -math.inf])), torch.tensor([math.nan, math.inf, -math.inf]))
    sub = torch.nextafter(torch.zeros(1, dtype=torch.float32), torch.ones(1, dtype=torch.float32))
    assert same_bits(f(-sub), torch.tensor([-1.0])) and same_bits(f(sub), torch.tensor([0.0]))


@pytest.mark.parametrize("shape", [(), (0,), (3, 0), (5,), (2, 3, 4), (1, 1, 1, 7)])
def test_shapes_including_empty_and_zero_dim(shape):
    x = torch.randn(shape) * 5
    y = f(x)
    assert y.shape == x.shape and y.dtype == x.dtype and same_bits(y, torch.floor(x))


def test_non_contiguous_input():
    x = (torch.randn(6, 8, dtype=torch.float64) * 5).t()[::2, 1::2]
    assert not x.is_contiguous()
    assert same_bits(f(x), torch.floor(x))


@pytest.mark.parametrize("dtype", FLOATS)
def test_backward_is_the_identity_even_for_odd_values(dtype):
    x = vectors(dtype).clone().requires_grad_(True)
    g = torch.linspace(-3, 3, x.numel()).to(dtype)
    g[1] = math.inf
    g[2] = -math.inf
    g[3] = math.nan
    (grad,) = torch.autograd.grad(f(x), x, grad_outputs=g)
    assert same_bits(grad, g)


def test_backward_through_backward_call_matches_autograd_grad():
    x = (torch.randn(50, dtype=torch.float64) * 4).requires_grad_(True)
    w = torch.randn(50, dtype=torch.float64)
    (f(x) * w).sum().backward()
    assert same_bits(x.grad, w)


def test_output_is_a_new_tensor_and_input_is_not_modified():
    x = torch.tensor([1.0, 2.0, -0.5, 3.0])
    before = x.clone()
    y = f(x)
    assert same_bits(x, before)
    assert y.data_ptr() != x.data_ptr()
    y.detach().fill_(99.0) if not y.requires_grad else None
    assert same_bits(x, before)


def test_input_without_grad_gives_output_without_grad():
    y = f(torch.randn(4))
    assert not y.requires_grad and y.grad_fn is None


def test_no_grad_records_no_graph():
    x = torch.randn(4, requires_grad=True)
    with torch.no_grad():
        y = f(x)
    assert not y.requires_grad and y.grad_fn is None
    assert same_bits(y, torch.floor(x.detach()))


def test_non_leaf_and_repeated_use_in_one_graph():
    a = torch.randn(10, dtype=torch.float64, requires_grad=True)
    z = a * 3.0 + 0.25                       # non-leaf
    out = f(z) + f(z * 0.5) + f(f(z))        # several uses, one nested
    out.sum().backward()
    # d/da = 3 * (1 + 0.5 + 1) because every use is an identity in the backward pass
    assert torch.allclose(a.grad, torch.full_like(a, 3.0 * 2.5), rtol=0, atol=1e-12)


def test_retain_graph_and_second_backward():
    x = torch.randn(6, dtype=torch.float64, requires_grad=True)
    y = (f(x) * torch.arange(6, dtype=torch.float64)).sum()
    y.backward(retain_graph=True)
    first = x.grad.clone()
    y.backward()
    assert same_bits(x.grad, first * 2)


def test_no_prints_and_no_warnings(capsys, recwarn):
    x = torch.tensor([math.nan, math.inf, -1.5], requires_grad=True)
    f(x).sum().backward()
    out = capsys.readouterr()
    assert out.out == "" and out.err == "" and len(recwarn) == 0


# ---- R5: inside the quantised activation --------------------------------------------------------------------------------------------

def ste_reference(z):
    """The same estimator spelled differently (the reference for the tests only)."""
    return z + (torch.floor(z) - z).detach()


def act_floor_then_clip(x, lam, L, fl):
    return lam * torch.clamp(fl(x * L / lam + 0.5) / L, 0.0, 1.0)


def act_clip_then_floor(x, lam, L, fl):
    return lam * (fl(torch.clamp(x / lam, 0.0, 1.0) * L + 0.5) / L)


ARRANGEMENTS = [act_floor_then_clip, act_clip_then_floor]


def lam_for(kind, dtype):
    torch.manual_seed(3)
    if kind == "scalar":
        return (torch.rand((), dtype=dtype) * 2 + 0.5).requires_grad_(True)
    return (torch.rand(1, 6, 1, 1, dtype=dtype) * 2 + 0.5).requires_grad_(True)       # per channel


@pytest.mark.parametrize("arrangement", ARRANGEMENTS)
@pytest.mark.parametrize("kind", ["scalar", "per_channel"])
@pytest.mark.parametrize("L", [2, 4, 8, 32])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_threshold_and_input_gradients_equal_the_identity_estimator(arrangement, kind, L, dtype):
    torch.manual_seed(1)
    x0 = torch.randn(8, 6, 5, 5, dtype=dtype) * 2.0
    lam = lam_for(kind, dtype)
    w = torch.randn(8, 6, 5, 5, dtype=dtype)

    xa = x0.clone().requires_grad_(True)
    ya = arrangement(xa, lam, L, f)
    ga = torch.autograd.grad((ya * w).sum(), [xa, lam])

    xb = x0.clone().requires_grad_(True)
    yb = arrangement(xb, lam, L, ste_reference)
    gb = torch.autograd.grad((yb * w).sum(), [xb, lam])

    with torch.no_grad():
        yc = arrangement(x0, lam.detach(), L, torch.floor)
    assert same_bits(ya.detach(), yc), "forward of the activation must equal the activation computed with plain floor"
    assert same_bits(ga[0], gb[0]) and same_bits(ga[1], gb[1]), "gradients must equal those of the identity estimator"
    assert float(ga[1].abs().sum()) > 0.0                     # the threshold really receives a gradient
    assert lam.grad is None                                    # autograd.grad does not accumulate


def test_threshold_gradient_is_nonzero_and_finite_for_a_typical_layer():
    lam = torch.full((1, 4, 1, 1), 1.3, dtype=torch.float64, requires_grad=True)
    x = torch.rand(16, 4, 3, 3, dtype=torch.float64) * 2.6
    y = act_floor_then_clip(x, lam, 8, f)
    y.sum().backward()
    assert torch.isfinite(lam.grad).all() and (lam.grad != 0).all()
