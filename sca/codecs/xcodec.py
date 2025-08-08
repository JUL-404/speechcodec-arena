"""XCodec — semantic-aware codec from NTU/AAAI'25.

This wrapper assumes the XCodec weights are on disk in the standard format
(see https://github.com/zhenye234/xcodec). We don't vendor the model code.
"""
from __future__ import annotations

import torch

from ..registry import register_codec
from .base import BaseCodec, CodecOutput


class XCodecCodec(BaseCodec):
    name = "xcodec-16k"
    sample_rate = 16000
    n_codebooks = 8
    codebook_size = 1024

    def __init__(self, ckpt_path: str, device: str = "cpu"):
        # heavy import guarded
        try:
            from xcodec.models.soundstream_hubert_new import SoundStream  # type: ignore
        except ImportError as e:
            raise ImportError(
                "xcodec not installed. See https://github.com/zhenye234/xcodec"
            ) from e
        self._model = SoundStream(
            n_filters=32, D=512, ratios=[8, 5, 4, 2],
            semantic_techer="hubert_base_general"
        )
        state = torch.load(ckpt_path, map_location="cpu")
        self._model.load_state_dict(state, strict=False)
        self._model = self._model.to(device).eval()
        self._device = device

    @property
    def frame_rate(self) -> float:
        return 50.0

    def encode(self, wav: torch.Tensor) -> CodecOutput:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        with torch.no_grad():
            codes = self._model.encode(wav.to(self._device), target_bw=4.0)
        return CodecOutput(tokens=codes, n_codebooks=self.n_codebooks, frame_rate=self.frame_rate)

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            wav = self._model.decode(tokens.to(self._device))
        return wav


@register_codec("xcodec-16k")
def _factory_xcodec(ckpt_path: str = "checkpoints/xcodec.bin", **kw):
    return XCodecCodec(ckpt_path=ckpt_path, **kw)
