"""Cheap offline tests — don't require any of the heavy codec deps."""
import math

import numpy as np
import pytest
import torch

from sca.metrics.efficiency import bitrate_bps, rtf
from sca.metrics.reconstruction import si_sdr
from sca.metrics.semantic import wer


def test_wer_perfect():
    assert wer("the cat sat", "the cat sat") == 0.0


def test_wer_one_sub():
    # 1/3 words wrong
    assert wer("the cat sat", "the cat ran") == pytest.approx(1 / 3)


def test_wer_empty_ref():
    assert wer("", "") == 0.0
    assert wer("", "hi there") == 1.0


def test_si_sdr_identity_is_infinite():
    x = torch.randn(1, 1, 16000)
    v = si_sdr(x, x)
    assert v > 100  # basically +inf


def test_si_sdr_scaling_invariant():
    x = torch.randn(1, 1, 16000)
    v1 = si_sdr(x, x * 3.14)
    v2 = si_sdr(x, x)
    # Scaling the estimate by a constant shouldn't change SI-SDR much
    assert abs(v1 - v2) < 1.0 or v1 > 100


def test_bitrate():
    # 8 codebooks of size 1024 at 50 fps ≈ 4000 bits/s
    v = bitrate_bps(8, 1024, 50)
    assert math.isclose(v, 4000.0, rel_tol=1e-6)


def test_rtf_positive():
    assert rtf(0.5, 1.0) == 0.5
    assert rtf(2.0, 1.0) == 2.0
