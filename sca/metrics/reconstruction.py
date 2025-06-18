"""Signal-level reconstruction metrics: PESQ, STOI, SI-SDR, MCD."""
from __future__ import annotations

import numpy as np
import torch

try:
    from pesq import pesq as _pesq
except ImportError:
    _pesq = None
try:
    from pystoi import stoi as _stoi
except ImportError:
    _stoi = None


def _to_mono_np(x: torch.Tensor) -> np.ndarray:
    if x.dim() == 3:
        x = x.squeeze(1)
    if x.dim() == 2:
        x = x.mean(0) if x.size(0) > 1 else x.squeeze(0)
    return x.detach().cpu().float().numpy()


def pesq_score(ref: torch.Tensor, est: torch.Tensor, sr: int) -> float:
    """PESQ is only defined for 8k (nb) and 16k (wb). Anything else -> resample."""
    if _pesq is None:
        raise ImportError("install pesq: pip install pesq")
    r, e = _to_mono_np(ref), _to_mono_np(est)
    n = min(r.size, e.size)
    r, e = r[:n], e[:n]
    if sr not in (8000, 16000):
        # Fall back to 16k — cheaper than choking
        import librosa
        r = librosa.resample(r, orig_sr=sr, target_sr=16000)
        e = librosa.resample(e, orig_sr=sr, target_sr=16000)
        sr = 16000
    mode = "wb" if sr == 16000 else "nb"
    return float(_pesq(sr, r, e, mode))


def stoi_score(ref: torch.Tensor, est: torch.Tensor, sr: int, extended: bool = False) -> float:
    if _stoi is None:
        raise ImportError("install pystoi: pip install pystoi")
    r, e = _to_mono_np(ref), _to_mono_np(est)
    n = min(r.size, e.size)
    return float(_stoi(r[:n], e[:n], sr, extended=extended))


def si_sdr(ref: torch.Tensor, est: torch.Tensor, eps: float = 1e-8) -> float:
    r = _to_mono_np(ref)
    e = _to_mono_np(est)
    n = min(r.size, e.size)
    r, e = r[:n], e[:n]
    alpha = np.dot(e, r) / (np.dot(r, r) + eps)
    target = alpha * r
    noise = e - target
    return float(10 * np.log10((np.sum(target ** 2) + eps) / (np.sum(noise ** 2) + eps)))


def mcd(ref: torch.Tensor, est: torch.Tensor, sr: int, n_mfcc: int = 25) -> float:
    """Mel-Cepstral Distortion (dB). Uses librosa MFCCs."""
    import librosa
    r, e = _to_mono_np(ref), _to_mono_np(est)
    n = min(r.size, e.size)
    mr = librosa.feature.mfcc(y=r[:n], sr=sr, n_mfcc=n_mfcc)
    me = librosa.feature.mfcc(y=e[:n], sr=sr, n_mfcc=n_mfcc)
    T = min(mr.shape[1], me.shape[1])
    diff = mr[1:, :T] - me[1:, :T]
    return float((10.0 / np.log(10.0)) * np.sqrt(2.0) * np.sqrt((diff ** 2).sum(0)).mean())
