from __future__ import annotations

import hashlib
from pathlib import Path

from cid.release import file_sha256


def test_file_sha256_streams_content(tmp_path: Path) -> None:
    path = tmp_path / "weights.bin"
    path.write_bytes(b"cid" * 100000)
    assert file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_tokenizer_preserves_registered_or_native_mask(tmp_path):
    import pytest
    from tokenizers import Tokenizer, models
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    from cid.release import save_release_tokenizer

    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"unknown": 0, "end": 1, "[MASK]": 2})),
        unk_token="unknown",
        eos_token="end",
    )
    for mask in [2, 3]:
        if mask == 3:
            tok.add_special_tokens({"mask_token": "<|cid_mask|>"})
        out = tmp_path / str(mask)
        save_release_tokenizer(tok, out, mask, 1)
        restored = AutoTokenizer.from_pretrained(out, local_files_only=True)
        assert restored.mask_token_id == mask and restored.eos_token_id == 1
        assert restored.get_vocab() == tok.get_vocab()
    with pytest.raises(ValueError, match="mask/EOS"):
        save_release_tokenizer(tok, tmp_path / "bad", 2, 1)
