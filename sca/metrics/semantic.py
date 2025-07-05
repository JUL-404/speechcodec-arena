"""Semantic preservation: how much of the linguistic content survives?

We run Whisper on both the reference and reconstructed audio and compute WER
between the two transcripts (or between rec and the ground-truth transcript
if one is available — more honest).
"""
from __future__ import annotations

import re
from typing import Optional

import torch


_WHISPER = None


def _get_whisper(model_size: str = "tiny"):
    global _WHISPER
    if _WHISPER is None:
        import whisper
        _WHISPER = whisper.load_model(model_size)
    return _WHISPER


def _clean(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def wer(ref: str, hyp: str) -> float:
    """Word Error Rate via Levenshtein on word sequences."""
    r = _clean(ref).split()
    h = _clean(hyp).split()
    if not r:
        return 0.0 if not h else 1.0
    # DP edit distance
    m, n = len(r), len(h)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[m][n] / m


def wer_between(ref_wav: torch.Tensor, est_wav: torch.Tensor, sr: int,
                ground_truth: Optional[str] = None, model_size: str = "tiny") -> float:
    import numpy as np
    model = _get_whisper(model_size)
    r = ref_wav.squeeze().cpu().float().numpy()
    e = est_wav.squeeze().cpu().float().numpy()
    if sr != 16000:
        import librosa
        r = librosa.resample(r, orig_sr=sr, target_sr=16000)
        e = librosa.resample(e, orig_sr=sr, target_sr=16000)
    r_text = model.transcribe(r.astype(np.float32))["text"]
    e_text = model.transcribe(e.astype(np.float32))["text"]
    return wer(ground_truth or r_text, e_text)
