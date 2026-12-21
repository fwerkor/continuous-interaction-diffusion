from __future__ import annotations

from dataclasses import fields, replace
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")
lfm = import_module("test_lfm_adapter")
ILLaDACIDConfig = lfm.ILLaDACIDConfig


def _model(backbone=None):
    torch.manual_seed(21)
    return lfm.LFMCIDAdapter(
        backbone or lfm.TinyLFMBackbone(),
        ILLaDACIDConfig(
            max_thought_slots=8,
            max_display_tokens=16,
            semantic_head_version=2,
            interaction_architecture="joint",
            backbone_protocol="lfm-native",
        ),
    )


def _batch():
    batch = lfm.make_batch()
    batch.prompt_ids[0] = torch.tensor([1, 2, 3])
    batch.display_ids[0] = torch.tensor([16, 16, 16, 7])
    return batch


def test_empty_thought_matches_native_and_new_slots_only_act_next_step():
    model = _model().eval()
    batch = _batch()
    batch.slot_occupancy.zero_()
    text = torch.cat((batch.prompt_ids, batch.display_ids[:, :-1]), 1)
    native = model.hidden_backbone()(
        inputs_embeds=model.input_embeddings(text),
        attention_mask=torch.ones_like(text),
        position_ids=torch.arange(text.size(1))[None],
        return_dict=True,
    ).last_hidden_state
    with torch.no_grad():
        model.output_heads.allocation_head.bias.fill_(100)
        model.output_heads.thought_delta.weight.normal_(std=0.01)
        output = model(batch)
        torch.testing.assert_close(
            output.display_logits[:, :-1], model.output_embeddings(native[:, 3:])
        )
        assert output.convergence_logits.item() < 0
        assert not torch.equal(output.thought_semantic[:, 0], output.thought_semantic[:, 1])
        batch.slot_occupancy[0, 0] = 1
        output2 = model(replace(batch, thought_semantic=output.thought_semantic))
        assert model.hidden_backbone().last_inputs_embeds.size(1) == text.size(1) + 1
        assert not torch.equal(output.display_logits, output2.display_logits)


def test_display_loss_reaches_live_thought_and_pretrained_weights_only_through_backbone():
    model = _model()
    batch = _batch()
    batch.thought_semantic.requires_grad_()
    calls = []
    handle = model.hidden_backbone().register_forward_hook(lambda *args: calls.append(True))
    output = model(batch)
    handle.remove()
    assert len(calls) == 1
    assert all(p.requires_grad for p in model.parameters())
    output.display_logits[0, 0, 5].backward()
    assert batch.thought_semantic.grad[0, 0].norm() > 0
    assert batch.thought_semantic.grad[0, 1].norm() == 0
    assert model.hidden_backbone().projection.weight.grad.norm() > 0
    assert model.input_embeddings.weight.grad.norm() > 0
    assert model.native_joint.slot_queries.weight.grad is None or (
        model.native_joint.slot_queries.weight.grad.norm() == 0
    )


def test_retired_slot_and_unaddressed_observations_are_invisible():
    from cid.lifecycle import MODELED_LIFECYCLES
    from cid.state import CellLifecycle

    model = _model().eval()
    batch = _batch()
    clean = model(batch)
    batch.lifecycle_features = torch.zeros(1, 2, len(MODELED_LIFECYCLES))
    batch.lifecycle_features[0, 1, MODELED_LIFECYCLES.index(CellLifecycle.RETIRED)] = 1
    batch.slot_occupancy.fill_(1)
    batch.thought_semantic[0, 1].fill_(1000)
    batch.percept_memory = torch.randn(1, 1, model.d_model)
    batch.percept_thought_mask = torch.tensor([[[False], [True]]])
    batch.percept_display_mask = torch.zeros(1, 4, 1, dtype=torch.bool)
    torch.testing.assert_close(model(batch).display_logits, clean.display_logits)
    batch.percept_thought_mask[0, 0] = True
    assert not torch.equal(model(batch).display_logits, clean.display_logits)


def test_mixed_lengths_preserve_native_convolution_boundaries():
    pytest.importorskip("transformers")
    from cid.model.lfm_bidirectional import Lfm2BidirectionalForMaskedLM, Lfm2Config

    config = Lfm2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        eos_token_id=7,
        mask_token_id=16,
        layer_types=["conv", "full_attention", "conv", "full_attention"],
    )
    model = _model(Lfm2BidirectionalForMaskedLM(config)).eval()
    batch = _batch()
    both = replace(
        batch,
        **{
            field.name: v.repeat(2, *([1] * (v.ndim - 1)))
            for field in fields(batch)
            if torch.is_tensor(v := getattr(batch, field.name))
        },
    )
    both.slot_occupancy[1].zero_()
    both.prompt_padding_mask = torch.tensor([[False] * 3, [False, True, False]])
    both.display_padding_mask = torch.tensor([[False] * 4, [False, False, False, True]])
    both.display_ids[1, 2] = 7
    single = replace(
        batch,
        prompt_ids=batch.prompt_ids[:, [0, 2]],
        display_ids=both.display_ids[1:, :3],
        display_noise=batch.display_noise[:, :3],
        slot_occupancy=torch.zeros_like(batch.slot_occupancy),
    )
    with torch.no_grad():
        mixed = model(both).display_logits
        torch.testing.assert_close(
            mixed[1, :2], model(single).display_logits[0, :2], rtol=1e-4, atol=1e-5
        )
        torch.testing.assert_close(mixed[0], model(batch).display_logits[0], rtol=1e-4, atol=1e-5)
