from __future__ import annotations

import hashlib
from pathlib import Path

from cid.release import file_sha256


def test_file_sha256_streams_content(tmp_path: Path) -> None:
    path = tmp_path / "weights.bin"
    path.write_bytes(b"cid" * 100000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
