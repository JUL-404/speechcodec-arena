"""EnCodec (Défossez et al., 2022) — facebook/encodec-24khz via transformers."""
from __future__ import annotations

import torch

from ..registry import register_codec
from .base import BaseCodec, CodecOutput


class EncodecCodec(BaseCodec):
    name = "encodec-24k"
    sample_rate = 24000

    def __init__(self, bandwidth: float = 6.0, device: str = "cpu"):
        from transformers import EncodecModel, AutoProcessor
        self._model = EncodecModel.from_pretrained("facebook/encodec_24khz").eval()
        self._proc = AutoProcessor.from_pretrained("facebook/encodec_24khz")
        self._bandwidth = bandwidth
        self._device = device
        self._model.to(device)
        # EnCodec @ 24kHz has 75 frames/sec; codebooks depend on bandwidth
        # 1.5 / 3.0 / 6.0 / 12.0 / 24.0 kbps -> 2 / 4 / 8 / 16 / 32 codebooks
        self.n_codebooks = int(bandwidth / 0.75)
        self.codebook_size = 1024

    @property
    def frame_rate(self) -> float:
        return 75.0

    def encode(self, wav: torch.Tensor) -> CodecOutput:
        if wav.dim() == 2:  # (B, T) -> (B, 1, T)
            wav = wav.unsqueeze(1)
        enc = self._model.encode(
            wav.to(self._device),
            bandwidth=self._bandwidth,
        )
        # enc.audio_codes: (num_frames, B, n_codebooks, T_chunk)
        codes = enc.audio_codes.squeeze(0)
        return CodecOutput(
            tokens=codes,
            n_codebooks=self.n_codebooks,
            frame_rate=self.frame_rate,
        )

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            out = self._model.decode(
                audio_codes=tokens.unsqueeze(0).to(self._device),
                audio_scales=[None],
            )
        return out.audio_values


@register_codec("encodec-24k-6kbps")
def _factory_encodec_6(**kw):
    return EncodecCodec(bandwidth=6.0, **kw)


@register_codec("encodec-24k-1.5kbps")
def _factory_encodec_1p5(**kw):
    return EncodecCodec(bandwidth=1.5, **kw)
