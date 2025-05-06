"""SpeechTokenizer (Zhang et al., 2023) — disentangles semantic vs acoustic.

First codebook carries semantic content (HuBERT-distilled), remaining 7
carry paralinguistic / acoustic info. This is especially interesting for
benchmarking semantic preservation separately from reconstruction.
"""
from __future__ import annotations

import torch

from ..registry import register_codec
from .base import BaseCodec, CodecOutput


class SpeechTokenizerCodec(BaseCodec):
    name = "speechtokenizer-16k"
    sample_rate = 16000
    n_codebooks = 8
    codebook_size = 1024

    def __init__(self, ckpt_dir: str, device: str = "cpu"):
        try:
            from speechtokenizer import SpeechTokenizer
        except ImportError as e:
            raise ImportError("pip install speechtokenizer") from e
        self._model = SpeechTokenizer.load_from_checkpoint(
            f"{ckpt_dir}/config.json",
            f"{ckpt_dir}/SpeechTokenizer.pt",
        ).to(device).eval()
        self._device = device

    @property
    def frame_rate(self) -> float:
        return 50.0

    def encode(self, wav: torch.Tensor) -> CodecOutput:
        if wav.dim() == 2:
            wav = wav.unsqueeze(1)
        with torch.no_grad():
            codes = self._model.encode(wav.to(self._device))
        # SpeechTokenizer returns (n_q, B, T) — transpose to our convention
        codes = codes.permute(1, 0, 2).contiguous()
        return CodecOutput(
            tokens=codes,
            n_codebooks=self.n_codebooks,
            frame_rate=self.frame_rate,
            extra={"semantic_tokens": codes[:, 0:1, :]},
        )

    def decode(self, tokens: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            codes = tokens.permute(1, 0, 2).to(self._device)
            wav = self._model.decode(codes)
        return wav


@register_codec("speechtokenizer-16k")
def _factory_speechtok(ckpt_dir: str = "checkpoints/speechtokenizer", **kw):
    return SpeechTokenizerCodec(ckpt_dir=ckpt_dir, **kw)
