"""Straight-through floor estimator for PyTorch.

Contract
--------
Forward:  ``y = torch.floor(x)``, bit for bit (dtype, shape, device and the sign of zero are
          preserved; non-finite values propagate as ``floor`` does).
Backward: the identity.  The incoming gradient is returned unchanged for every element,
          whatever the value of ``x`` (no masking, scaling, clamping or zeroing).

This is the straight-through estimator used inside the quantisation-aware activation of the
"Optimal ANN-SNN Conversion for High-accuracy and Ultra-low-latency Spiking Neural Networks"
method (QCFS), where a trainable threshold is combined with a step function whose true
derivative is zero almost everywhere.  Only the estimator is implemented here, not the
activation.
"""
from __future__ import annotations

from typing import Any

import torch


class _StraightThroughFloor(torch.autograd.Function):
    """Custom autograd node: ``floor`` going forward, identity going backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        # ``torch.floor`` allocates a fresh output and leaves ``x`` untouched.
        return torch.floor(x)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        # Identity: hand the upstream gradient straight to the input.
        return grad_output


def straight_through_floor(x: torch.Tensor) -> torch.Tensor:
    """Return ``torch.floor(x)`` in the forward pass and pass gradients through unchanged.

    Forward is exactly ``torch.floor``; backward is exactly the identity map on the incoming
    gradient (the straight-through estimator of the QCFS ANN-SNN conversion method).
    """
    return _StraightThroughFloor.apply(x)
