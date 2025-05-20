"""Efficiency metrics: bitrate (bits/sec) and RTF (real-time factor)."""
from __future__ import annotations


def bitrate_bps(n_codebooks: int, codebook_size: int, frame_rate: float) -> float:
    import math
    return n_codebooks * math.log2(codebook_size) * frame_rate


def rtf(processing_seconds: float, audio_seconds: float) -> float:
    """<1.0 means faster than real-time."""
    if audio_seconds <= 0:
        return float("inf")
    return processing_seconds / audio_seconds
