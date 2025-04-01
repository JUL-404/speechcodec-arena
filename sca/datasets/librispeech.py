"""A subset of LibriSpeech dev-clean / test-clean.

We don't re-download every run — we expect the files to already be on disk
under ``root``. See ``scripts/download_subset.py`` to grab a small slice.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

from ..io import load_wav


@dataclass
class Utterance:
    id: str
    path: str
    speaker: str
    transcript: str


class LibriSpeechSubset:
    def __init__(self, root: str, target_sr: int = 16000, max_items: int | None = None):
        self.root = root
        self.target_sr = target_sr
        self.items: List[Utterance] = self._index(root)
        if max_items is not None:
            self.items = self.items[:max_items]

    def _index(self, root: str) -> List[Utterance]:
        items: List[Utterance] = []
        for speaker in sorted(os.listdir(root)):
            spk_dir = os.path.join(root, speaker)
            if not os.path.isdir(spk_dir):
                continue
            for chapter in sorted(os.listdir(spk_dir)):
                ch_dir = os.path.join(spk_dir, chapter)
                if not os.path.isdir(ch_dir):
                    continue
                trans_path = os.path.join(ch_dir, f"{speaker}-{chapter}.trans.txt")
                transcripts = {}
                if os.path.exists(trans_path):
                    with open(trans_path) as f:
                        for line in f:
                            uid, _, text = line.partition(" ")
                            transcripts[uid] = text.strip()
                for fn in sorted(os.listdir(ch_dir)):
                    if not fn.endswith(".flac"):
                        continue
                    uid = fn[:-5]
                    items.append(Utterance(
                        id=uid,
                        path=os.path.join(ch_dir, fn),
                        speaker=speaker,
                        transcript=transcripts.get(uid, ""),
                    ))
        return items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        u = self.items[i]
        return {
            "id": u.id,
            "wav": load_wav(u.path, self.target_sr),
            "speaker": u.speaker,
            "transcript": u.transcript,
        }
