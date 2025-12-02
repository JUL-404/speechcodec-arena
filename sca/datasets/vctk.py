"""VCTK corpus loader — same shape as LibriSpeechSubset.

VCTK has per-speaker directories, .wav files and .txt transcripts side by
side. We only index speakers with both audio and transcripts available.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from ..io import load_wav


@dataclass
class VCTKItem:
    id: str
    path: str
    speaker: str
    transcript: str


class VCTKSubset:
    def __init__(self, root: str, target_sr: int = 16000, max_items: int | None = None):
        self.target_sr = target_sr
        self.items: List[VCTKItem] = []
        wav_root = os.path.join(root, "wav48_silence_trimmed")
        text_root = os.path.join(root, "txt")
        # Some distributions ship .wav, some .flac; handle both.
        for spk in sorted(os.listdir(wav_root)):
            spk_dir = os.path.join(wav_root, spk)
            txt_dir = os.path.join(text_root, spk)
            if not os.path.isdir(spk_dir) or not os.path.isdir(txt_dir):
                continue
            for fn in sorted(os.listdir(spk_dir)):
                if not (fn.endswith(".wav") or fn.endswith(".flac")):
                    continue
                uid = fn.rsplit(".", 1)[0]
                txt = os.path.join(txt_dir, f"{uid}.txt")
                if not os.path.exists(txt):
                    continue
                with open(txt) as f:
                    transcript = f.read().strip()
                self.items.append(VCTKItem(uid, os.path.join(spk_dir, fn), spk, transcript))
        if max_items:
            self.items = self.items[:max_items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        u = self.items[i]
        return {"id": u.id, "wav": load_wav(u.path, self.target_sr),
                "speaker": u.speaker, "transcript": u.transcript}
