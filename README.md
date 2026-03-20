# speechcodec-arena

> One dataset, one set of metrics, many codecs. Apples-to-apples comparison
> of neural speech codecs & tokenizers.

Comparing speech codecs usually means reading three different repos, three
different inference scripts, and squinting at PESQ numbers that were computed
on slightly different subsets. This project reduces that to one config file.

## Codecs supported

| Codec              | SR     | Codebooks × CBsize | Source |
|--------------------|--------|--------------------|--------|
| `encodec-24k`      | 24 kHz | up to 32 × 1024    | facebook/encodec |
| `dac-16k` / `dac-24k` | 16/24 kHz | 9 × 1024    | descript |
| `speechtokenizer-16k` | 16 kHz | 8 × 1024         | ZhangXInFD/SpeechTokenizer |
| `xcodec-16k`       | 16 kHz | 8 × 1024           | zhenye234/xcodec |

Plugging in a new codec is one file under `sca/codecs/` that subclasses
`BaseCodec` and is decorated with `@register_codec("name")`.

## Metrics

- **Reconstruction**: PESQ (wb), STOI, SI-SDR, MCD
- **Semantic preservation**: WER measured on Whisper transcripts of the
  reconstructed vs. ground-truth audio
- **Efficiency**: bitrate (bits/sec), RTF (real-time factor)

## Quick start

```bash
pip install -e .
# grab a small subset of LibriSpeech dev-clean
python scripts/download_subset.py --out data
# run a small CPU-only benchmark
python scripts/run_benchmark.py --config configs/small_cpu.yaml \
    --output reports/small.json
python scripts/render_report.py --input reports/small.json \
    --output reports/small.md
```

## Full benchmark

```bash
python scripts/run_benchmark.py --config configs/default.yaml \
    --output reports/results.json
```

This runs every registered codec on 100 LibriSpeech dev-clean utterances and
computes the full metric suite. On a single 3090, a run takes ~8 minutes.

## Layout

```
sca/
  codecs/
    base.py
    encodec.py, dac.py, speechtokenizer.py, xcodec.py
  metrics/
    reconstruction.py   # PESQ / STOI / SI-SDR / MCD
    semantic.py         # WER via Whisper
    efficiency.py       # bitrate, RTF
  datasets/
    librispeech.py
  runner.py             # pulls it all together
  registry.py           # @register_codec

scripts/
  run_benchmark.py
  render_report.py
  download_subset.py

configs/
  default.yaml          # GPU, all metrics
  small_cpu.yaml        # CPU, minimal metrics
```

## Adding your own codec

Create `sca/codecs/my_codec.py`:

```python
from ..registry import register_codec
from .base import BaseCodec, CodecOutput

class MyCodec(BaseCodec):
    name = "my-codec"
    sample_rate = 16000
    n_codebooks = 4
    codebook_size = 1024

    @property
    def frame_rate(self): return 50.0

    def encode(self, wav): ...
    def decode(self, tokens): ...

@register_codec("my-codec")
def _factory(**kw):
    return MyCodec(**kw)
```

Then add `- name: my-codec` to your config.

## Caveats

- We don't redistribute any model weights — you need to follow each codec's
  own installation steps (some are pip-installable, some need you to clone
  and download a checkpoint).
- PESQ is only well-defined at 8k/16k; anything else gets resampled first.
- WER numbers use the *tiny* Whisper by default for speed — bump to
  `base`/`small` in `sca/metrics/semantic.py` for more reliable numbers.
