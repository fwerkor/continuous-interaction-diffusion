from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import AutoModel, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from cid.model.encoding import ILLaDATextEncoder
from cid.model.illada import ILLaDACIDConfig
from cid.model.loading import (
    load_cid_adapter_from_pretrained,
    load_cid_tokenizer,
    tokenizer_source_identity,
)
from cid.release import file_sha256
from cid.release_stage_a import export_stage_a
from cid.stage_c import attach_display_adapter, save_display_adapter


@pytest.mark.parametrize("tied", [False, True])
def test_stage_a_and_display_sidecar_export(tmp_path: Path, tied: bool):
    base = tmp_path / "base"
    raw = tmp_path / "stage-a.pt"
    side = tmp_path / "stage-c.pt"
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(
                {**{f"t{i}": i for i in range(30)}, "EOS": 30, "UNK": 31}, unk_token="UNK"
            )
        ),
        unk_token="UNK",
        eos_token="EOS",
    )
    tok.save_pretrained(base)
    bc = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        eos_token_id=30,
        tie_word_embeddings=tied,
    )
    LlamaForCausalLM(bc).save_pretrained(base)
    cfg = ILLaDACIDConfig(
        max_thought_slots=8,
        max_display_tokens=16,
        display_canvas_tokens=8,
        max_need_slots=2,
        max_argument_slots=2,
        max_anchor_slots=2,
        max_link_slots=2,
        semantic_head_version=2,
    )
    a = load_cid_adapter_from_pretrained(
        str(base), config=cfg, freeze_backbone=True, torch_dtype=torch.bfloat16
    )
    a.set_cid_modules_dtype(torch.float32)
    tok = load_cid_tokenizer(str(base))
    trainable = {k: v.detach() for k, v in a.named_parameters() if v.requires_grad}
    torch.save(
        dict(
            neural_contract_version=6,
            adapter_config=asdict(cfg),
            trainer_config=dict(semantic_pooling="order-aware-v2"),
            trainer_state=dict(optimizer_steps=4),
            model_state=trainable,
            trainable_names=tuple(trainable),
            dataset_sha256="toy",
            backbone=dict(
                model_type=a.backbone.config.model_type,
                hidden_size=a.d_model,
                vocab_size=a.vocab_size,
                mask_token_id=a.mask_token_id,
                identity=a._cid_backbone_identity,
            ),
            tokenizer_identity=tokenizer_source_identity(tok),
        ),
        raw,
    )
    snap = ILLaDATextEncoder(a, tok, pooling_mode="order-aware-v2")
    target_weight = a.input_embeddings.weight.detach().clone()
    stage_c = attach_display_adapter(a, rank=2, alpha=3)
    stage_c.up.weight.data.fill_(0.02)
    vec = torch.arange(32).float().view(1, 1, -1) / 32
    with torch.no_grad():
        expected = stage_c(vec)
    assert expected.abs().max() > 0
    save_display_adapter(side, a, base_checkpoint=str(raw), base_kind="stage-a")
    kwargs = dict(
        release_name="tiny",
        base_model_id="synthetic/tiny",
        stage_c=side,
        backbone_dtype=torch.bfloat16,
        expected_stage_a_sha256=file_sha256(raw),
        expected_stage_c_sha256=file_sha256(side),
    )
    with pytest.raises(ValueError, match="Stage C digest"):
        export_stage_a(
            raw, base, tmp_path / "wrong", **{**kwargs, "expected_stage_c_sha256": "0" * 64}
        )
    out = tmp_path / "portable"
    manifest = export_stage_a(raw, base, out, **kwargs)
    loaded = AutoModel.from_pretrained(out, trust_remote_code=True, local_files_only=True)
    assert all(file_sha256(out / f) == h for f, h in manifest["inference_source_files"].items())
    assert manifest["stage_c_display"]["source_sha256"] == file_sha256(side)
    assert loaded.cid_adapter.input_embeddings.weight.dtype == torch.bfloat16
    for key, dtype in loaded.config.stage_a_nonpersistent_buffer_dtypes.items():
        before = a.backbone.get_buffer(key)
        after = loaded.cid_adapter.backbone.get_buffer(key)
        assert str(before.dtype) == str(after.dtype) == dtype
        assert torch.equal(before, after)
    assert loaded.cid_adapter.stage_c_display.up.weight.dtype == torch.float32
    assert torch.equal(loaded.semantic_embedding_weight, target_weight)
    assert loaded.config.semantic_embedding["semantic_noise_scale"] == snap.semantic_noise_scale
    assert torch.equal(loaded.cid_adapter.stage_c_display(vec), expected)
    assert set(dict(loaded.cid_adapter.named_parameters())) == set(dict(a.named_parameters()))
    for k, v in a.named_parameters():
        assert torch.equal(v, dict(loaded.cid_adapter.named_parameters())[k]), k


def test_offline_pinned_hub_source_accepts_verified_copy_only(tmp_path, monkeypatch):
    import shutil

    from huggingface_hub import constants

    from cid.release_stage_a import pinned_hub_base_matches

    commit = "a" * 40
    repo = "org/test"
    cache = tmp_path / "models--org--test"
    snap = cache / "snapshots" / commit
    blob = cache / "blobs" / "dummy"
    snap.mkdir(parents=True)
    blob.parent.mkdir()
    blob.write_bytes(b"weights")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "config.json").write_text("{}")
    (snap / "modeling.py").write_text("# original")
    copied = tmp_path / "copied"
    shutil.copytree(snap, copied)

    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    identity = f"hf:{repo}@{commit}"
    assert pinned_hub_base_matches(snap, repo, identity)
    assert pinned_hub_base_matches(copied, repo, identity)
    assert not pinned_hub_base_matches(copied, "different/org", identity)
    assert not pinned_hub_base_matches(copied, repo, f"hf:{repo}@{'b' * 40}")
    assert not pinned_hub_base_matches(copied, repo, f"hf:{repo}@main")
    (copied / "modeling.py").write_text("# changed")
    assert not pinned_hub_base_matches(copied, repo, identity)
    (copied / "modeling.py").write_text("# original")
    (copied / "model.safetensors").write_bytes(b"changed")
    assert not pinned_hub_base_matches(copied, repo, identity)
