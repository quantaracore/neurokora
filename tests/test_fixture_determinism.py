"""GPU-R1 / P1 regression tests (T1): the shared random fixtures give the same data on every device.

The fixtures draw on the CPU global generator (seeded by the autouse _seed_everything fixture) and move the
tensors to `device` afterwards. Formerly they drew directly on `device`; on CUDA that uses the CUDA generator,
a different stream, so a CUDA machine trained on different data than a CPU machine.
"""
import pytest
import torch

from conftest import draw_synthetic_4d, draw_synthetic_5d

SHAPES = {draw_synthetic_4d: ((16, 1, 32, 32), (16,)), draw_synthetic_5d: ((8, 4, 1, 32, 32), (8,))}


def _old_cpu_draw(xshape, n):
    """The former fixture body on CPU (`device=cpu`), regenerated under the autouse seed."""
    torch.manual_seed(0)
    return torch.randn(*xshape, device="cpu"), torch.randint(0, 5, (n,), device="cpu")


def _check(xy, device, xshape, n):
    x, y = xy
    assert x.device.type == device.type and y.device.type == device.type
    assert x.dtype == torch.float32 and y.dtype == torch.int64
    ox, oy = _old_cpu_draw(xshape, n)
    assert torch.equal(x.cpu(), ox) and torch.equal(y.cpu(), oy)          # bit-identical to the CPU draw


def test_synthetic_4d_fixture_is_the_cpu_draw(synthetic_4d_data, device):
    _check(synthetic_4d_data, device, (16, 1, 32, 32), 16)


def test_synthetic_5d_fixture_is_the_cpu_draw(synthetic_5d_data, device):
    _check(synthetic_5d_data, device, (8, 4, 1, 32, 32), 8)


def _devices():
    devs = ["cpu", "meta"]                     # "meta" stands in for a device with its own RNG (runs on CPU)
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("dev", _devices())
@pytest.mark.parametrize("draw", [draw_synthetic_4d, draw_synthetic_5d], ids=["4d", "5d"])
def test_fixture_draw_uses_the_cpu_generator_on_every_device(draw, dev):
    """The draw consumes exactly the CPU global stream, whatever the target device.

    A draw made directly on "meta" (or "cuda") would not advance the CPU generator, so this fails on a CPU-only
    machine if the fixtures go back to drawing on the device.
    """
    xshape, yshape = SHAPES[draw]
    torch.manual_seed(0)
    x, y = draw(torch.device(dev))
    state_after = torch.get_rng_state()
    ox, oy = _old_cpu_draw(xshape, yshape[0])
    assert torch.equal(state_after, torch.get_rng_state()), "the fixture did not draw on the CPU generator"
    assert x.device.type == dev and tuple(x.shape) == xshape and tuple(y.shape) == yshape
    if dev != "meta":                                                        # meta tensors carry no values
        assert torch.equal(x.cpu(), ox) and torch.equal(y.cpu(), oy)
