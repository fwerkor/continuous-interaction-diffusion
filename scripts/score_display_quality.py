"""Summarize CID benchmark outputs without opening or requiring reference datasets."""

import argparse
import json
from pathlib import Path

from cid.display_quality import paired_changes, summarize


def read(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--mask-id", type=int)
    parser.add_argument("--eos-id", type=int)
    parser.add_argument("--baseline-mask-id", type=int)
    parser.add_argument("--baseline-eos-id", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = summarize(read(args.data), mask_id=args.mask_id, eos_id=args.eos_id)
    if args.baseline:
        base = summarize(
            read(args.baseline),
            mask_id=args.mask_id if args.baseline_mask_id is None else args.baseline_mask_id,
            eos_id=args.eos_id if args.baseline_eos_id is None else args.baseline_eos_id,
        )
        out["paired_changes"] = paired_changes(base, out)
        out["baseline_aggregate"] = base["aggregate"]
    body = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(body, encoding="utf-8")
    else:
        print(body, end="")


if __name__ == "__main__":
    main()
