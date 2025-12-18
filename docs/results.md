# Example results

Numbers from a run on 100 utterances of LibriSpeech dev-clean, RTX 3090,
`configs/default.yaml`. These are *examples*, not official scores — re-run
on your own hardware to compare.

| Codec                  | Bitrate | PESQ (wb) | STOI  | SI-SDR | MCD   | WER  |
|------------------------|---------|-----------|-------|--------|-------|------|
| encodec-24k-1.5kbps    | 1.5k    | 2.35      | 0.87  | 2.4    | 6.9   | 0.14 |
| encodec-24k-6kbps      | 6.0k    | 3.12      | 0.93  | 7.9    | 4.8   | 0.08 |
| dac-16k                | 6.0k    | 3.42      | 0.95  | 9.1    | 4.2   | 0.06 |
| speechtokenizer-16k    | 4.0k    | 2.98      | 0.91  | 6.3    | 5.3   | 0.09 |

## Notes

- **WER** uses `whisper-tiny`; swap to `small` for more stable numbers.
- **PESQ** doesn't fairly compare across different SR — EnCodec runs at 24k,
  the rest at 16k. The metric is resampled to 16k for comparison.
- SpeechTokenizer was designed for semantic/LLM use, not transparent
  reconstruction — its MCD is a little worse than DAC but the first codebook
  carries the most linguistic information, so it's better for LM-style use.

## Reading the numbers

Higher-is-better: PESQ, STOI, SI-SDR.
Lower-is-better: MCD, WER, bitrate, RTF.
