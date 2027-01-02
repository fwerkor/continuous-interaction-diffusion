"""Export an audited Stage A checkpoint with its native frozen semantic embedding."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from cid.model.encoding import ILLaDATextEncoder
from cid.model.huggingface import build_unified_cid_config
from cid.model.illada import ILLaDACIDConfig
from cid.model.loading import (
    backbone_identity_matches,
    backbone_source_identity,
    load_cid_adapter_from_pretrained,
    load_cid_tokenizer,
    tokenizer_identity_matches,
)
from cid.model.training import load_cid_adapter_open_state
from cid.release import file_sha256, save_portable_weights, save_release_tokenizer, source_commit
from cid.release_portable import write_portable_modules
from cid.stage_c import STAGE_C_FORMAT, load_display_adapter


def stage_a_config(raw: dict[str, Any]) -> ILLaDACIDConfig:
    values = dict(raw.get("adapter_config", {}))
    # Legacy checkpoints predate the protocol/initialization feature flags.
    # These defaults reconstruct their original behavior, not today's launch recipe.
    for k, v in {
        "backbone_protocol": "cid",
        "interaction_architecture": "joint",
        "display_initialization": "legacy",
        "thought_tokens": 0,
    }.items():
        values.setdefault(k, v)
    return ILLaDACIDConfig(**values)


def pinned_hub_base_matches(base: Path, repo_id: str, identity: str) -> bool:
    """Verify a cached immutable HF revision or its content-identical offline copy."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    expected, sep, revision = identity.removeprefix("hf:").rpartition("@")
    if not sep or expected != repo_id or not re.fullmatch("[0-9a-fA-F]{40}", revision):
        return False
    try:
        reference = Path(
            snapshot_download(repo_id=repo_id, revision=revision, local_files_only=True)
        )
    except LocalEntryNotFoundError:
        return False

    # Trust the installed Hub cache, not a user-supplied directory name.
    def sources(root: Path) -> dict[str, str]:
        return {str(f.relative_to(root)): file_sha256(f) for f in root.rglob("*.py")}

    return backbone_source_identity(str(base)) == backbone_source_identity(
        str(reference)
    ) and sources(base) == sources(reference)


def export_stage_a(
    checkpoint: Path,
    base: Path,
    output: Path,
    *,
    release_name: str,
    base_model_id: str,
    backbone_dtype: torch.dtype = torch.bfloat16,
    stage_c: Path | None = None,
    expected_stage_a_sha256: str | None = None,
    expected_stage_c_sha256: str | None = None,
) -> dict[str, Any]:
    checkpoint = checkpoint.resolve()
    base = base.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    if backbone_dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError("unsupported backbone dtype")
    sha = file_sha256(checkpoint)
    if expected_stage_a_sha256 and sha != expected_stage_a_sha256:
        raise ValueError("Stage A digest mismatch")
    if stage_c is not None and (not expected_stage_a_sha256 or not expected_stage_c_sha256):
        raise ValueError("pin both checkpoint digests before attaching a Stage C sidecar")
    raw = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    if raw.get("neural_contract_version") != 6:
        raise ValueError("requires Stage A neural contract v6")
    cfg = stage_a_config(raw)
    identity = raw["backbone"].get("identity")
    pinned = isinstance(identity, str) and identity.startswith("hf:")
    if pinned and not pinned_hub_base_matches(base, base_model_id, identity):
        raise ValueError("Stage A pinned HF base is unavailable offline or does not match")
    tok = load_cid_tokenizer(str(base), local_files_only=True)
    adapter = load_cid_adapter_from_pretrained(
        str(base),
        config=cfg,
        freeze_backbone=True,
        torch_dtype=backbone_dtype,
        low_cpu_mem_usage=True,
        local_files_only=True,
    )
    adapter.set_cid_modules_dtype(torch.float32)
    geometry = raw["backbone"]
    if (
        (
            geometry["model_type"],
            geometry["hidden_size"],
            geometry["vocab_size"],
            geometry["mask_token_id"],
        )
        != (
            adapter.backbone.config.model_type,
            adapter.d_model,
            adapter.vocab_size,
            adapter.mask_token_id,
        )
        or not identity
        or (not pinned and not backbone_identity_matches(adapter, identity))
    ):
        raise ValueError("Stage A base geometry/identity mismatch")
    if not tokenizer_identity_matches(tok, raw["tokenizer_identity"]):
        raise ValueError("Stage A tokenizer identity mismatch")
    state = raw["model_state"]
    if (
        set(state) != set(raw["trainable_names"])
        or set(state) - dict(adapter.named_parameters()).keys()
    ):
        raise ValueError("unexpected or missing trainable parameters in Stage A checkpoint")
    missing = load_cid_adapter_open_state(adapter, state)
    if missing:
        raise ValueError(f"Stage A artifact lacks trained parameters: {missing}")
    pooling = str(raw.get("trainer_config", {}).get("semantic_pooling", "mean-v1"))
    snap = ILLaDATextEncoder.from_frozen_snapshot(
        adapter,
        tok,
        device="cpu",
        dtype=adapter.input_embeddings.weight.dtype,
        pooling_mode=pooling,
    ).frozen_snapshot_state()
    display = None
    if stage_c is not None:
        stage_c = stage_c.resolve()
        if file_sha256(stage_c) != expected_stage_c_sha256:
            raise ValueError("Stage C digest mismatch")
        payload = torch.load(stage_c, map_location="cpu", weights_only=True)
        if payload.get("base_kind") not in ("", None, "stage-a"):
            raise ValueError("Stage C is not for a Stage A checkpoint")
        recorded = payload.get("base_checkpoint")
        orig = Path(recorded) if recorded else None
        if orig and orig.is_file() and orig.resolve() != checkpoint and file_sha256(orig) != sha:
            raise ValueError("recorded Stage C parent does not match requested Stage A weights")
        module = load_display_adapter(stage_c, adapter)
        display = dict(
            format=STAGE_C_FORMAT,
            rank=module.rank,
            alpha=module.alpha,
            source_sha256=expected_stage_c_sha256,
            parent_sha256=sha,
        )
    bb = json.loads((base / "config.json").read_text())
    bb.update(
        vocab_size=adapter.vocab_size,
        mask_token_id=adapter.mask_token_id,
        eos_token_id=adapter.eos_token_id,
    )
    conf = build_unified_cid_config(
        backbone_config=bb,
        adapter_config=cfg,
        semantic_state=snap,
        neural_contract_version=6,
        base_model=base_model_id,
        release_name=release_name,
    )
    conf.stage_a_backbone_dtype = str(backbone_dtype)
    # from_pretrained preserves native precision for nonpersistent derived buffers
    # (iLLaDA RoPE frequencies are FP32 even when its weights are BF16).
    conf.stage_a_nonpersistent_buffer_dtypes = {
        f"{prefix}.{name}" if prefix else name: str(buffer.dtype)
        for prefix, module in adapter.backbone.named_modules()
        for name, buffer in module.named_buffers(recurse=False)
        if name in module._non_persistent_buffers_set and buffer.is_floating_point()
    }
    conf.stage_c_display = display
    # The HF model's saved state is exactly (adapter + independent frozen semantic buffer);
    # reuse the already-restored module instead of building a second multi-billion model.
    shell = torch.nn.Module()
    shell.add_module("adapter", adapter)
    shell.register_buffer("semantic_embedding_weight", snap["weight"], persistent=True)
    output.mkdir(parents=True)
    save_portable_weights(shell, output / "model.safetensors")
    conf.save_pretrained(output)
    write_portable_modules(output)
    save_release_tokenizer(tok, output, adapter.mask_token_id, adapter.eos_token_id)
    if (base / "LICENSE").is_file():
        shutil.copy2(base / "LICENSE", output / "LICENSE")
    release = dict(
        kind="cid-stage-a-portable",
        format_version=2,
        release_name=release_name,
        base_model=base_model_id,
        source_checkpoint_sha256=sha,
        adapter_config=asdict(cfg),
        neural_contract_version=6,
        dataset_sha256=raw.get("dataset_sha256"),
        semantic_pooling=pooling,
        stage_a_backbone_dtype=str(backbone_dtype),
        stage_c_display=display,
        semantic_embedding_snapshot=dict(conf.semantic_embedding),
        source_checkpoint=checkpoint.name,
        trainer_state=raw.get("trainer_state", {}),
        inference_code_commit=source_commit(),
        inference_source_files={f.name: file_sha256(f) for f in sorted(output.glob("*.py"))},
        weights={"file": "model.safetensors", "sha256": file_sha256(output / "model.safetensors")},
    )
    (output / "cid_config.json").write_text(json.dumps(release, indent=2) + "\n")
    return release
