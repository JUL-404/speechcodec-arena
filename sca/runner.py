"""Core benchmark runner: codec x dataset x metrics -> dict of scores."""
from __future__ import annotations

import time
from collections import defaultdict
from typing import Dict, Iterable, List

import numpy as np
import torch

from .codecs.base import BaseCodec
from .io import match_length
from .metrics.reconstruction import pesq_score, si_sdr, stoi_score, mcd
from .metrics.semantic import wer_between


DEFAULT_METRICS = ["pesq", "stoi", "si_sdr"]


class Runner:
    def __init__(self, codec: BaseCodec, metrics: List[str] = None, device: str = "cpu"):
        self.codec = codec
        self.metrics = metrics or DEFAULT_METRICS
        self.device = device

    def _one(self, wav: torch.Tensor, transcript: str | None = None) -> dict:
        wav = wav.to(self.device)
        # Drop very short clips — most metrics break on <250 ms
        sr = self.codec.sample_rate
        if wav.size(-1) < int(sr * 0.25):
            return {}
        t0 = time.time()
        out = self.codec.encode(wav.unsqueeze(0))
        enc_t = time.time() - t0
        t0 = time.time()
        rec = self.codec.decode(out.tokens)
        dec_t = time.time() - t0
        rec = rec.squeeze(0).cpu()  # (1, T)
        ref, est = match_length(wav.cpu(), rec)
        sr = self.codec.sample_rate

        scores = {"encode_s": enc_t, "decode_s": dec_t}
        for m in self.metrics:
            try:
                if m == "pesq":
                    scores[m] = pesq_score(ref, est, sr if sr == 16000 else 8000)
                elif m == "stoi":
                    scores[m] = stoi_score(ref, est, sr)
                elif m == "si_sdr":
                    scores[m] = si_sdr(ref, est)
                elif m == "mcd":
                    scores[m] = mcd(ref, est, sr)
                elif m == "wer":
                    scores[m] = wer_between(ref, est, sr, ground_truth=transcript)
                else:
                    raise KeyError(m)
            except Exception as exc:  # noqa: BLE001 — one bad file shouldn't kill a run
                scores[m] = float("nan")
                scores.setdefault("_errors", []).append(f"{m}: {exc}")
        return scores

    def run(self, dataset: Iterable) -> Dict[str, float]:
        agg: Dict[str, list] = defaultdict(list)
        n = 0
        for sample in dataset:
            wav = sample["wav"]
            sc = self._one(wav, transcript=sample.get("transcript"))
            for k, v in sc.items():
                if isinstance(v, (int, float)) and not np.isnan(v):
                    agg[k].append(v)
            n += 1
        summary = {k: float(np.mean(vs)) for k, vs in agg.items()}
        summary["n_samples"] = n
        summary["codec"] = self.codec.name
        summary["bitrate_kbps"] = round(self.codec.bitrate() / 1000, 3)
        return summary
