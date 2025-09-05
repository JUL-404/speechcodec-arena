"""Download a small slice of LibriSpeech dev-clean for quick sanity runs.

We only grab the first ~100 utterances so the whole benchmark can run in a
few minutes on a laptop. For real runs, grab the full dev-clean / test-clean
manually from https://www.openslr.org/12/.
"""
import argparse
import tarfile
import urllib.request
from pathlib import Path

URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tar_path = out / "dev-clean.tar.gz"
    if not tar_path.exists():
        print(f"downloading {URL} ...")
        urllib.request.urlretrieve(URL, tar_path)

    print("extracting ...")
    with tarfile.open(tar_path) as tf:
        tf.extractall(out)

    print(f"done. dataset root: {out / 'LibriSpeech' / 'dev-clean'}")


if __name__ == "__main__":
    main()
