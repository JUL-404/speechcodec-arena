"""Audio I/O helpers — always returns (1, T) at target sample_rate."""
from __future__ import annotations

import torch
import torchaudio


def load_wav(path: str, target_sr: int) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    if wav.size(0) > 1:
        wav = wav.mean(0, keepdim=True)  # force mono
    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)
    return wav  # (1, T)


def save_wav(path: str, wav: torch.Tensor, sr: int) -> None:
    if wav.dim() == 3:
        wav = wav.squeeze(0)  # (1, T)
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(path, wav.cpu().float(), sr)


def match_length(ref: torch.Tensor, est: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Trim both tensors to the shorter length on the time axis."""
    t = min(ref.size(-1), est.size(-1))
    return ref[..., :t], est[..., :t]
