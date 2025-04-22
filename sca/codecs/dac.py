"""Descript Audio Codec — https://github.com/descriptinc/descript-audio-codec."""
from __future__ import annotations

import torch

from ..registry import register_codec
from .base import BaseCodec, CodecOutput


class DACCodec(BaseCodec):
    name = "dac-16k"
    sample_rate = 16000

    def __init__(self, model_type: str = "16khz", device: str = "cpu"):
        try:
            import dac
        except ImportError as e:
            raise ImportError("pip install descript-audio-codec") from e
        path = dac.utils.download(model_type=model_type)
        self._model = dac.DAC.load(path).to(device).eval()
        self._device = device
        self.n_codebooks = self._model.n_codebooks
        self.codebook_size = self._model.codebook_size

    @property
    def frame_rate(self) -> float:
        # DAC 16k: 50 frames/s; 24k: 75; 44k: ~86
        hop = self._model.hop_length
        return self.sample_rate / hop

    def encode(self, wav: torch.Tensor) -> CodecOutput:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        with torch.no_grad():
            wav = wav.to(self._device).float()
            out = self._model.encode(wav)
            # out is (z, codes, latents, commitment, codebook_loss) — API
            # varies by version; stick to codes
            codes = out[1] if isinstance(out, tuple) else out.codes
        return CodecOutput(
            tokens=codes,
            n_codebooks=self.n_codebooks,
            frame_rate=self.frame_rate,
        )

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z = self._model.quantizer.from_codes(tokens.to(self._device))[0]
            wav = self._model.decode(z)
        return wav


@register_codec("dac-16k")
def _factory_dac_16k(**kw):
    return DACCodec(model_type="16khz", **kw)


@register_codec("dac-24k")
def _factory_dac_24k(**kw):
    c = DACCodec(model_type="24khz", **kw)
    c.sample_rate = 24000
    return c
