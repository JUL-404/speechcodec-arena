"""Entry point. Runs a set of codecs against a dataset and dumps results JSON."""
import argparse
import json
import os
from pathlib import Path

import yaml

# Ensure all codec wrappers register themselves
import sca.codecs.encodec  # noqa: F401
import sca.codecs.dac  # noqa: F401
import sca.codecs.speechtokenizer  # noqa: F401
import sca.codecs.xcodec  # noqa: F401
from sca import get_codec, list_codecs
from sca.datasets import LibriSpeechSubset
from sca.runner import Runner


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--output", default="reports/results.json")
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    dataset = LibriSpeechSubset(
        root=cfg["dataset"]["root"],
        target_sr=cfg["dataset"]["target_sr"],
        max_items=cfg["dataset"].get("max_items", 50),
    )
    print(f"Loaded {len(dataset)} utterances from {cfg['dataset']['root']}")

    device = cfg.get("device", "cpu")
    metrics = cfg.get("metrics", ["pesq", "stoi", "si_sdr"])

    all_results = []
    for codec_entry in cfg["codecs"]:
        name = codec_entry["name"]
        kwargs = codec_entry.get("kwargs", {})
        print(f"\n=== Running {name} ===")
        codec = get_codec(name, device=device, **kwargs)
        # re-sample wavs if codec sample_rate differs from dataset
        if codec.sample_rate != dataset.target_sr:
            print(f"  note: codec sr={codec.sample_rate} != dataset sr={dataset.target_sr}")
        runner = Runner(codec, metrics=metrics, device=device)
        summary = runner.run(dataset)
        print("  ", {k: v for k, v in summary.items() if k not in ("codec",)})
        all_results.append(summary)

    os.makedirs(Path(args.output).parent, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
