#!/usr/bin/env python3
"""Reproduce the v1.4 training and validation files from checksummed overlays."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .build_cid_dataset_v13 import materialize as materialize_v13
else:
    from build_cid_dataset_v13 import materialize as materialize_v13


def copy_checked(source, destination, expected: dict) -> None:
    digest = hashlib.sha256()
    size = count = 0
    last = b""
    while chunk := source.read(4 * 1024 * 1024):
        digest.update(chunk)
        size += len(chunk)
        count += chunk.count(b"\n")
        last = chunk[-1:]
        if destination is not None:
            destination.write(chunk)
    if size != expected["bytes"] or digest.hexdigest() != expected["sha256"]:
        raise ValueError("file checksum or byte count mismatch")
    if "examples" in expected and (count != expected["examples"] or last != b"\n"):
        raise ValueError("JSONL record count or final newline mismatch")


def materialize_v14(base: Path, release: Path, output: Path, validation: Path) -> None:
    manifest = json.loads((release / "manifest.json").read_text())
    if manifest["version"] != "1.4":
        raise ValueError("expected v1.4 manifest")
    inputs = [base, release / "manifest.json", *(release / n for n in manifest["files"])]
    paths = {p.resolve() for p in inputs}
    if output.resolve() in paths or validation.resolve() in paths:
        raise ValueError("output would overwrite an input")
    if output.resolve() == validation.resolve():
        raise ValueError("training and validation outputs must differ")
    for name, entry in manifest["files"].items():
        with (release / name).open("rb") as src:
            copy_checked(src, None, entry)
    output.parent.mkdir(parents=True, exist_ok=True)
    validation.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as td,
        TemporaryDirectory(dir=validation.parent) as vd,
    ):
        train_tmp = Path(td) / "train.jsonl"
        val_tmp = Path(vd) / "validation.jsonl"
        with train_tmp.open("wb") as dst:
            with base.open("rb") as src:
                copy_checked(src, dst, manifest["base_materialized"])
            name = "conditional-thought-train.jsonl"
            with (release / name).open("rb") as src:
                copy_checked(src, dst, {
                    **manifest["files"][name],
                    "examples": manifest["conditional_thought_train"],
                })
        with train_tmp.open("rb") as src:
            copy_checked(src, None, manifest["training"])
        with (
            gzip.open(release / "training-run-validation.jsonl.gz", "rb") as src,
            val_tmp.open("wb") as dst,
        ):
            copy_checked(src, dst, manifest["validation"])
        train_tmp.replace(output)
        val_tmp.replace(validation)
    print(f"materialized {manifest['training']['examples']} training and "
          f"{manifest['validation']['examples']} validation trajectories")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--base", type=Path, help="Original release/training-trajectories.jsonl")
    group.add_argument("--materialized-v13", type=Path, help="Verified v1.3 training JSONL")
    parser.add_argument("--v13-dir", type=Path)
    parser.add_argument("--v14-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--validation-output", required=True, type=Path)
    args = parser.parse_args()
    if args.materialized_v13 is not None:
        materialize_v14(args.materialized_v13, args.v14_dir, args.output, args.validation_output)
        return
    if args.v13_dir is None:
        parser.error("--base requires --v13-dir")
    v13_inputs = [args.base, args.v13_dir / "manifest.json"]
    v13_manifest = json.loads((args.v13_dir / "manifest.json").read_text())
    v13_inputs.extend(args.v13_dir / name for name in v13_manifest["files"])
    outputs = {args.output.resolve(), args.validation_output.resolve()}
    if {p.resolve() for p in v13_inputs} & outputs:
        parser.error("refusing to overwrite an original input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as td:
        intermediate = Path(td) / "v13.jsonl"
        materialize_v13(args.base, args.v13_dir, intermediate)
        materialize_v14(intermediate, args.v14_dir, args.output, args.validation_output)


if __name__ == "__main__":
    main()
