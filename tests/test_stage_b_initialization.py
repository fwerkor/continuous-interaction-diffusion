from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_training import TinyBackbone

from cid.model import ILLaDACIDAdapter, ILLaDACIDConfig
from cid.model.training import initialize_stage_b_from_fsdp_checkpoint


def test_stage_b_initialization_rejects_non_fsdp_source(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text(json.dumps({"kind": "legacy"}))
    adapter = ILLaDACIDAdapter(TinyBackbone(), ILLaDACIDConfig(), freeze_backbone=True)
    with pytest.raises(ValueError, match="Stage B FSDP"):
        initialize_stage_b_from_fsdp_checkpoint(adapter, tmp_path)


def test_stage_b_initialization_rejects_incompatible_adapter(tmp_path: Path) -> None:
    (tmp_path / "metadata.json").write_text(json.dumps({
        "kind": "cid-stage-b-fsdp",
        "neural_contract_version": 6,
        "adapter_config": {"max_thought_slots": 999},
    }))
    adapter = ILLaDACIDAdapter(TinyBackbone(), ILLaDACIDConfig(), freeze_backbone=True)
    with pytest.raises(ValueError, match="adapter configuration"):
        initialize_stage_b_from_fsdp_checkpoint(adapter, tmp_path)
