"""Reproduce the synthetic SplitScope review, with both split fingerprints pinned."""

from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
TRAIN = "cf9346f1a7f68562f86747ce502c5f2e1fe2d6ca83ed54944658eb9f8a12d2ac"
TEST = "0b2857c16e1974a07f89eb8d21f3e1db71b7b73b1b1a444961fe5fe5a8f4f798"


def main():
    flags = sys.argv[1:]
    if flags not in ([], ["--json"]):
        print("usage: python -B demo.py [--json]", file=sys.stderr)
        return 2
    return subprocess.run(
        [sys.executable, "-B", "splitscope.py", "examples/train.jsonl", "examples/test.jsonl",
         "--review", "examples/review.jsonl", "--outcomes", "examples/outcomes.jsonl",
         "--expect-train-sha256", TRAIN, "--expect-test-sha256", TEST, *flags],
        cwd=ROOT,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
