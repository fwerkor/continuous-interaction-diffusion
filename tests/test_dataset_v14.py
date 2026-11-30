from __future__ import annotations

import gzip
import hashlib
import json

import pytest

from scripts.build_cid_dataset_v14 import materialize_v14


def entry(data: bytes, *, jsonl: bool = False) -> dict:
    result = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    if jsonl:
        result["examples"] = data.count(b"\n")
    return result


def test_exact_materialization_and_atomic_validation(tmp_path):
    base = tmp_path / "v13.jsonl"
    base.write_bytes(b'{"example_id":"base"}\n')
    release = tmp_path / "v14"
    release.mkdir()
    train = b'{"example_id":"conditional-train"}\n'
    val = b'{"example_id":"conditional-validation"}\n'
    files = {
        "conditional-thought-train.jsonl": train,
        "conditional-thought-validation.jsonl": val,
        "training-run-validation.jsonl.gz": gzip.compress(val, mtime=0),
    }
    for name, data in files.items():
        (release / name).write_bytes(data)
    manifest = {
        "version": "1.4",
        "base_materialized": entry(base.read_bytes(), jsonl=True),
        "conditional_thought_train": 1,
        "training": entry(base.read_bytes() + train, jsonl=True),
        "validation": entry(val, jsonl=True),
        "files": {name: entry(data) for name, data in files.items()},
    }
    (release / "manifest.json").write_text(json.dumps(manifest))
    output = tmp_path / "train.jsonl"
    validation = tmp_path / "validation.jsonl"
    materialize_v14(base, release, output, validation)
    assert output.read_bytes() == base.read_bytes() + train
    assert validation.read_bytes() == val
    with pytest.raises(ValueError, match="overwrite"):
        materialize_v14(base, release, base, validation)
    base.write_bytes(b'{"example_id":"corrupt"}\n')
    with pytest.raises(ValueError, match="checksum"):
        materialize_v14(base, release, output, validation)
    assert output.read_bytes() == b'{"example_id":"base"}\n' + train
    assert validation.read_bytes() == val
