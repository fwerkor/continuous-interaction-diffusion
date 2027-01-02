from __future__ import annotations

from importlib import import_module
from pathlib import Path

import pytest


def _optional_model_dependency(name: str):
    try:
        return import_module(name)
    except (ImportError, RuntimeError) as exc:
        pytest.skip(
            f"optional model dependency {name!r} is unavailable: {exc}",
            allow_module_level=True,
        )


torch = _optional_model_dependency("torch")
transformers = _optional_model_dependency("transformers")
safetensors_torch = _optional_model_dependency("safetensors.torch")

load_file = safetensors_torch.load_file
Lfm2Config = import_module("transformers.models.lfm2.configuration_lfm2").Lfm2Config
cid_huggingface = import_module("cid.model.huggingface")
CIDConfig = cid_huggingface.CIDConfig
CIDModel = cid_huggingface.CIDModel
unified_state_from_legacy = cid_huggingface.unified_state_from_legacy


def _tiny_cid_config() -> CIDConfig:
    backbone = Lfm2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        layer_types=["full_attention"],
        block_dim=32,
        block_multiple_of=8,
        conv_dim=32,
        conv_dim_out=32,
        num_heads=4,
        use_cache=False,
    ).to_dict()
    backbone["mask_token_id"] = 16
    return CIDConfig(
        backbone_config=backbone,
        adapter_config={
            "max_thought_slots": 8,
            "max_display_tokens": 16,
            "display_canvas_tokens": 8,
            "num_roles": 6,
            "num_lifecycles": 4,
            "num_anchor_kinds": 7,
            "num_link_relations": 8,
            "num_object_kinds": 7,
            "num_refresh_actions": 3,
            "max_need_slots": 2,
            "max_argument_slots": 2,
            "max_anchor_slots": 2,
            "max_link_slots": 2,
            "external_dropout": 0.0,
        },
        semantic_embedding={
            "format_version": 1,
            "encoding_version": 2,
            "pooling_mode": "order-aware-v2",
            "d_model": 32,
            "vocab_size": 64,
            "dtype": "torch.bfloat16",
            "semantic_noise_scale": 0.02,
            "tensor_key": "semantic_embedding_weight",
        },
        neural_contract_version=5,
    )


def test_cid_model_round_trips_as_one_safetensors_file(tmp_path: Path) -> None:
    model = CIDModel(_tiny_cid_config())
    expected_semantic = torch.arange(64 * 32, dtype=torch.bfloat16).reshape(64, 32)
    model.semantic_embedding_weight.copy_(expected_semantic)

    model.save_pretrained(tmp_path, safe_serialization=True, max_shard_size="5GB")

    assert (tmp_path / "model.safetensors").is_file()
    assert not list(tmp_path.glob("model-*-of-*.safetensors"))
    saved = load_file(tmp_path / "model.safetensors", device="cpu")
    assert "semantic_embedding_weight" in saved
    assert any(name.startswith("adapter.backbone.") for name in saved)
    assert any(name.startswith("adapter.output_heads.") for name in saved)

    restored = CIDModel.from_pretrained(tmp_path, low_cpu_mem_usage=True)
    assert restored.semantic_embedding_weight.dtype is torch.bfloat16
    assert torch.equal(restored.semantic_embedding_weight, expected_semantic)


def test_v6_unified_model_requires_stable_semantic_head() -> None:
    legacy = _tiny_cid_config()
    with pytest.raises(ValueError, match="semantic_head_version=2"):
        CIDConfig(
            backbone_config=legacy.backbone_config,
            adapter_config=legacy.adapter_config,
            semantic_embedding=legacy.semantic_embedding,
            neural_contract_version=6,
        )
    stable = CIDConfig(
        backbone_config=legacy.backbone_config,
        adapter_config={**legacy.adapter_config, "semantic_head_version": 2},
        semantic_embedding=legacy.semantic_embedding,
        neural_contract_version=6,
    )
    model = CIDModel(stable)
    assert model.adapter.output_heads.semantic_head_version == 2


def test_unified_state_prefixes_legacy_components() -> None:
    backbone = {"lfm2.embed_tokens.weight": torch.ones(2, 3)}
    cid = {"channel_embedding.weight": torch.full((3, 3), 2.0)}
    semantic = {
        "format_version": 1,
        "encoding_version": 2,
        "pooling_mode": "order-aware-v2",
        "d_model": 3,
        "weight": torch.full((2, 3), 3.0),
    }

    state = unified_state_from_legacy(backbone, cid, semantic)

    assert set(state) == {
        "adapter.backbone.lfm2.embed_tokens.weight",
        "adapter.channel_embedding.weight",
        "semantic_embedding_weight",
    }


def test_llada_moe_unified_round_trip_preserves_weights(tmp_path: Path) -> None:
    from cid.model.illada import ILLaDACIDConfig

    backbone_config = {
        "model_type": "llada",
        "hidden_size": 32,
        "dense_intermediate_size": 48,
        "expert_intermediate_size": 16,
        "shared_expert_intermediate_size": None,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "rope_theta": 50000,
        "partial_rotary_factor": 1,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_layer_freq": [1],
        "norm_topk_prob": True,
        "router_aux_loss_coef": 0.01,
        "mask_token_id": 63,
        "eos_token_id": 62,
        "use_cache": False,
    }
    config = cid_huggingface.build_unified_cid_config(
        backbone_config=backbone_config,
        adapter_config=ILLaDACIDConfig(
            max_thought_slots=8,
            max_display_tokens=16,
            display_canvas_tokens=8,
            max_need_slots=2,
            max_argument_slots=2,
            max_anchor_slots=2,
            max_link_slots=2,
            semantic_head_version=2,
        ),
        semantic_state={
            "format_version": 1,
            "encoding_version": 2,
            "pooling_mode": "order-aware-v2",
            "d_model": 32,
            "weight": torch.arange(64 * 32, dtype=torch.int32)
            .remainder(97)
            .sub(48)
            .to(torch.bfloat16)
            .reshape(64, 32),
            "semantic_noise_scale": 0.02,
        },
        neural_contract_version=6,
        base_model="inclusionAI/LLaDA-MoE-7B-A1B-Base",
        release_name="tiny-moe-export-test",
    )
    model = CIDModel(config)
    assert model.cid_adapter.is_llada_moe
    model.semantic_embedding_weight.zero_()
    # Respect an explicitly gathered/transformed state, including sharded HF serialization.
    state = model.state_dict()
    key = "adapter.backbone.lm_head.weight"
    assert model.cid_adapter.backbone.lm_head.weight.data_ptr() != (
        model.cid_adapter.backbone.get_input_embeddings().weight.data_ptr()
    )
    state[key] = torch.full_like(state[key], 0.125)
    model.save_pretrained(
        tmp_path, state_dict=state, safe_serialization=True, max_shard_size="24KB"
    )
    assert (tmp_path / "model.safetensors.index.json").is_file()
    restored = cid_huggingface.load_cid_model_from_pretrained(tmp_path)
    assert restored.cid_adapter.is_llada_moe
    for key, value in state.items():
        restored_value = restored.state_dict()[key]
        assert torch.equal(value, restored_value) or bool(
            (torch.isnan(value) & torch.isnan(restored_value)).all()
        ), key


@pytest.mark.parametrize("family", ["lfm2", "llama", "llada", "illada"])
def test_hf_release_cold_load_independent_of_checkout(tmp_path: Path, family: str) -> None:
    import os
    import subprocess
    import sys

    from cid.release_portable import write_portable_modules

    config = _tiny_cid_config()
    if family == "llama":
        config.backbone_config = transformers.LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
            eos_token_id=2,
            tie_word_embeddings=False,
        ).to_dict()
        config.backbone_config["mask_token_id"] = 63
        config.backbone_config["dtype"] = "bfloat16"
    elif family == "illada":
        config.backbone_config = dict(
            model_type="illada",
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=64,
            max_position_embeddings=128,
            mask_token_id=5,
            eos_token_id=2,
            tie_word_embeddings=True,
        )
    elif family == "llada":
        config.backbone_config = dict(
            model_type="llada",
            hidden_size=32,
            dense_intermediate_size=48,
            expert_intermediate_size=16,
            shared_expert_intermediate_size=None,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=4,
            vocab_size=64,
            max_position_embeddings=128,
            rope_theta=50000,
            partial_rotary_factor=1,
            num_experts=4,
            num_experts_per_tok=2,
            moe_layer_freq=[1],
            norm_topk_prob=True,
            router_aux_loss_coef=0.01,
            mask_token_id=63,
            eos_token_id=62,
            use_cache=False,
            tie_word_embeddings=False,
        )
    config.auto_map = {
        "AutoConfig": "configuration_cid.CIDConfig",
        "AutoModel": "modeling_cid.CIDModel",
    }
    model = CIDModel(config).eval()
    if family == "llama":
        assert model.cid_adapter.input_embeddings.weight.dtype == torch.float32
        # Not representable in BF16: restoring through the upstream config must not round it.
        with torch.no_grad():
            model.cid_adapter.input_embeddings.weight[3, 0] = 0.12345678
    model.semantic_embedding_weight.zero_()
    release = tmp_path / "release"
    model.save_pretrained(release, safe_serialization=True)
    write_portable_modules(release)
    # Fixed input, independent of the class's source namespace.
    ids = torch.tensor([[1, 3, 5]])
    with torch.no_grad():
        source = (
            model.cid_adapter.backbone(input_ids=ids, attention_mask=torch.ones_like(ids))
            .logits[0, -1]
            .float()
        )
    assert torch.isfinite(source).all()
    torch.save(source, tmp_path / "reference.pt")
    env = {
        **os.environ,
        "HF_HOME": str(tmp_path / "hf"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
    }
    # A subprocess with a clean dynamic cache and no permissible ambient cid package.
    code = """
import importlib.abc, pathlib, sys, torch
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ('cid', 'cid_model'):
            raise ImportError('ambient CID import: '+fullname)
sys.meta_path.insert(0, Guard())
from transformers import AutoConfig, AutoModel
q=pathlib.Path(sys.argv[1])
opts=dict(trust_remote_code=True, local_files_only=True)
c=AutoConfig.from_pretrained(q, **opts)
m=AutoModel.from_pretrained(q, trust_remote_code=True, local_files_only=True).eval()
assert c.model_type=='cid' and type(m).__module__.startswith('transformers_modules.')
assert m.config.backbone_config['mask_token_id']==c.backbone_config['mask_token_id']
if m.config.backbone_config['model_type']=='llada':
    bb=m.cid_adapter.backbone
    assert bb.lm_head.weight.data_ptr()!=bb.get_input_embeddings().weight.data_ptr()
if m.config.backbone_config['model_type']=='llama':
    w=m.cid_adapter.input_embeddings.weight
    assert w.dtype==torch.float32 and abs(w[3,0].item()-0.12345678)<1e-8
if m.config.backbone_config['model_type']=='illada':
    bb=m.cid_adapter.backbone
    assert bb.get_output_embeddings().weight.data_ptr()==bb.get_input_embeddings().weight.data_ptr()
ids=torch.tensor([[1,3,5]])
with torch.no_grad():
    y=m.cid_adapter.backbone(input_ids=ids,attention_mask=torch.ones_like(ids)).logits[0,-1].float()
ref=torch.load(q.parent/'reference.pt',weights_only=True)
torch.testing.assert_close(y,ref,rtol=1e-5,atol=1e-6)
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, str(release)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr
