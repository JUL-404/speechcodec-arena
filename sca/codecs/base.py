"""Base interface every codec in the arena implements.

The goal is that all codecs — EnCodec, DAC, SpeechTokenizer, XCodec — look
identical from the benchmark's point of view:

    codec.encode(wav)  -> tokens (B, n_codebooks, T_frames) + n_frames
    codec.decode(tokens) -> wav (B, 1, T_samples)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class CodecOutput:
    tokens: torch.Tensor        # (B, n_codebooks, T_frames), long
    n_codebooks: int
    frame_rate: float           # tokens per second per codebook
    extra: Optional[dict] = None


class BaseCodec(ABC):
    name: str = "base"
    sample_rate: int = 16000
    n_codebooks: int = 1
    codebook_size: int = 1024

    @abstractmethod
    def encode(self, wav: torch.Tensor) -> CodecOutput:
        """wav: (B, 1, T_samples) or (B, T_samples) at self.sample_rate."""

    @abstractmethod
    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, n_codebooks, T_frames) -> wav (B, 1, T_samples)."""

    def bitrate(self) -> float:
        """Bits/sec assuming full codebook utilisation."""
        import math
        bits_per_frame = self.n_codebooks * math.log2(self.codebook_size)
        return bits_per_frame * self.frame_rate

    @property
    def frame_rate(self) -> float:
        raise NotImplementedError

    def to(self, device):  # convenience, optional
        return self
