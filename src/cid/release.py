"""Export an FSDP Stage B checkpoint to the unified Hugging Face CID format."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import torch
import torch.distributed.checkpoint as dcp
from safetensors import safe_open
from safetensors.torch import save_file

from cid.model.huggingface import CIDModel, build_unified_cid_config
from cid.model.illada import ILLaDACIDConfig
from cid.model.loading import load_cid_adapter_from_pretrained, load_cid_tokenizer
from cid.release_portable import write_portable_modules

RELEASE_FILES = (
    "LICENSE",
    ".gitattributes",
)


def save_release_tokenizer(
    tokenizer: Any, output: Path, mask_token_id: int, eos_token_id: int
) -> None:
    """Persist the exact inference vocabulary and registered MASK/EOS IDs."""
    if tokenizer.mask_token_id is None:
        mask = tokenizer.convert_ids_to_tokens(mask_token_id)
        if mask is None or tokenizer.convert_tokens_to_ids(mask) != mask_token_id:
            raise ValueError("trained mask token is absent from the base tokenizer")
        tokenizer.mask_token = mask
    if tokenizer.mask_token_id != mask_token_id or tokenizer.eos_token_id != eos_token_id:
        raise ValueError("tokenizer mask/EOS differ from the trained CID contract")
    tokenizer.save_pretrained(output)


def save_portable_weights(model: torch.nn.Module, path: Path) -> None:
    """For tied heads keep the input-embedding key, as expected by HF lazy loading."""
    state = model.state_dict()
    adapter = model.adapter
    input_module = adapter.input_embeddings
    output_module = adapter.output_embeddings
    metadata = {"format": "pt"}
    if input_module.weight is output_module.weight and input_module is not output_module:
        names = {id(module): name for name, module in model.named_modules()}
        input_key = names[id(input_module)] + ".weight"
        output_key = names[id(output_module)] + ".weight"
        del state[output_key]
        metadata[output_key] = input_key
    # Unexpected aliases fail explicitly rather than silently dropping unrelated parameters.
    save_file(state, str(path), metadata=metadata)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def export_stage_b_checkpoint(
    checkpoint: Path,
    base_model: Path,
    output: Path,
    release_name: str,
    *,
    base_model_id: str = "LiquidAI/LFM2.5-Encoder-350M-Diffusion",
) -> dict[str, Any]:
    """Load sharded weights once and write a self-contained portable release."""
    checkpoint = checkpoint.resolve()
    base_model = base_model.resolve()
    output = output.resolve()
    metadata = json.loads((checkpoint / "metadata.json").read_text(encoding="utf-8"))
    adapter_config = ILLaDACIDConfig(**metadata["adapter_config"])
    adapter = load_cid_adapter_from_pretrained(
        str(base_model),
        config=adapter_config,
        freeze_backbone=True,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    state = {"model": adapter.state_dict()}
    dcp.load(state, checkpoint_id=checkpoint / "distributed")
    training_state = state["model"]
    assert metadata["backbone"]["identity"] == adapter._cid_backbone_identity
    # Preserve the actual trained vocabulary and structural IDs, not unconverted AR metadata.
    vocab_size = adapter.vocab_size
    mask_token_id, eos_token_id = adapter.mask_token_id, adapter.eos_token_id
    del adapter

    backbone_config = json.loads((base_model / "config.json").read_text(encoding="utf-8"))
    backbone_config.update(
        vocab_size=vocab_size, mask_token_id=mask_token_id, eos_token_id=eos_token_id
    )
    tokenizer = load_cid_tokenizer(str(base_model), local_files_only=True)
    semantic = torch.load(
        checkpoint / "semantic-embedding.pt", map_location="cpu", weights_only=False
    )
    config = build_unified_cid_config(
        backbone_config=backbone_config,
        adapter_config=metadata["adapter_config"],
        semantic_state=semantic,
        neural_contract_version=int(metadata["neural_contract_version"]),
        base_model=base_model_id,
        release_name=release_name,
    )
    model = CIDModel(config)
    unified = {f"adapter.{key}": value.contiguous() for key, value in training_state.items()}
    unified["semantic_embedding_weight"] = semantic["weight"].to(torch.bfloat16).contiguous()
    expected = model.state_dict()
    missing = sorted(set(expected) - set(unified))
    unexpected = sorted(set(unified) - set(expected))
    if missing or unexpected:
        raise ValueError(f"unified weight mismatch: missing={missing}, unexpected={unexpected}")
    for key, value in expected.items():
        if value.shape != unified[key].shape:
            raise ValueError(
                f"weight shape mismatch for {key}: {value.shape} != {unified[key].shape}"
            )
    model.load_state_dict(unified, strict=True)
    model.eval()

    if output.exists():
        raise FileExistsError(f"release output already exists: {output}")
    output.mkdir(parents=True)
    save_portable_weights(model, output / "model.safetensors")
    config.save_pretrained(output)
    write_portable_modules(output)
    for name in RELEASE_FILES:
        source = base_model / name
        if source.exists():
            shutil.copy2(source, output / name)

    save_release_tokenizer(tokenizer, output, mask_token_id, eos_token_id)

    with safe_open(output / "model.safetensors", framework="pt") as handle:
        saved_keys = list(handle.keys())
    saved_training = [key for key in saved_keys if key != "semantic_embedding_weight"]
    parameter_count = sum(
        training_state[key.removeprefix("adapter.")].numel() for key in saved_training
    )
    backbone_count = sum(
        training_state[key.removeprefix("adapter.")].numel()
        for key in saved_training
        if key.startswith("adapter.backbone.")
    )
    epoch = metadata.get("epoch_progress", {}).get("epoch")
    release = {
        "format_version": 2,
        "kind": "cid-stage-b-portable",
        "release_name": release_name,
        "base_model": base_model_id,
        "adapter_config": metadata["adapter_config"],
        "backbone": {
            "hidden_size": config.backbone_config["hidden_size"],
            "mask_token_id": config.backbone_config["mask_token_id"],
            "model_type": config.backbone_config["model_type"],
            "vocab_size": config.backbone_config["vocab_size"],
        },
        "neural_contract_version": int(metadata["neural_contract_version"]),
        "dataset_sha256": metadata["dataset_sha256"],
        "semantic_pooling": metadata["semantic_pooling"],
        "semantic_embedding_snapshot": {
            "format_version": int(semantic["format_version"]),
            "encoding_version": int(semantic["encoding_version"]),
            "pooling_mode": str(semantic["pooling_mode"]),
            "d_model": int(semantic["d_model"]),
            "vocab_size": int(semantic["weight"].shape[0]),
            "dtype": str(semantic["weight"].dtype),
            "semantic_noise_scale": float(semantic["semantic_noise_scale"]),
            "tensor_key": "semantic_embedding_weight",
            "file": "model.safetensors",
        },
        "weights": {
            "file": "model.safetensors",
            "layout": "unified-cid-model",
            "tensor_count": len(saved_keys),
            "sha256": file_sha256(output / "model.safetensors"),
            "model_parameter_count": parameter_count,
            "backbone_parameter_count": backbone_count,
            "cid_parameter_count": parameter_count - backbone_count,
            "semantic_snapshot_value_count": int(semantic["weight"].numel()),
        },
        "source_checkpoint": checkpoint.name,
        "trainer_state": {"epoch": epoch},
        "inference_code_commit": source_commit(),
    }
    (output / "cid_config.json").write_text(json.dumps(release, indent=2) + "\n", encoding="utf-8")
    return release
