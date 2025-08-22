"""Render a results.json into a markdown table for easy copy-paste."""
import argparse
import json
from pathlib import Path


HEADERS = ["codec", "bitrate_kbps", "pesq", "stoi", "si_sdr", "mcd", "wer", "encode_s", "decode_s"]


def fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="reports/report.md")
    args = p.parse_args()

    data = json.load(open(args.input))

    lines = ["# speechcodec-arena results", ""]
    lines.append("| " + " | ".join(HEADERS) + " |")
    lines.append("|" + "|".join(["---"] * len(HEADERS)) + "|")
    for row in data:
        lines.append("| " + " | ".join(fmt(row.get(h)) for h in HEADERS) + " |")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
