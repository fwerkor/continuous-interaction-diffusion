"""Cross-backbone ordered Thought: shared evidence and native diffusion logits."""

from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from test_illada_adapter import TinyILLaDABackbone, make_batch  # noqa: E402
from test_llada_moe_adapter import TinyLLaDAMoEBackbone, _batch  # noqa: E402

from cid.model import ILLaDACIDAdapter, ILLaDACIDConfig  # noqa: E402


def ordered_config(**kwargs):
    return ILLaDACIDConfig(
        backbone_protocol="cid-ordered", thought_tokens=4,
        max_thought_slots=8, max_display_tokens=16, **kwargs,
    )


def test_generic_ordered_requires_preallocated_and_nonempty_tokens():
    config = ordered_config()
    assert config.display_initialization == "preallocated"
    with pytest.raises(ValueError, match="Thought tokens"):
        ILLaDACIDConfig(backbone_protocol="cid-ordered")
    with pytest.raises(ValueError, match="preallocated"):
        ordered_config(display_initialization="legacy")


def test_display_only_literal_evidence_changes_logits_without_pooled_vector_change():
    torch.manual_seed(123)
    adapter = ILLaDACIDAdapter(TinyILLaDABackbone(), ordered_config(), freeze_backbone=True)
    batch = make_batch(batch_size=1, thought_slots=2, display_length=6)
    batch.slot_occupancy.zero_()
    batch.display_ids.fill_(adapter.mask_token_id)
    batch.display_ids[:, -1] = adapter.eos_token_id
    batch.percept_memory.zero_()
    batch.percept_ids = torch.tensor([[[17, 18, -1], [27, -1, -1], [37, -1, -1]]])
    batch.percept_thought_mask = torch.zeros(1, 2, 3, dtype=torch.bool)
    batch.percept_display_mask = torch.zeros(1, 6, 3, dtype=torch.bool)
    batch.percept_display_mask[:, :, 0] = True

    original = adapter(batch).display_logits
    # Only the literal of an addressed source changes; the semantic memory is fixed.
    changed = batch.percept_ids.clone()
    changed[0, 0, 1] = 19
    assert not torch.allclose(
        adapter(replace(batch, percept_ids=changed)).display_logits, original,
    )
    unaddressed = batch.percept_ids.clone()
    unaddressed[0, 1, 0] = 29
    torch.testing.assert_close(
        adapter(replace(batch, percept_ids=unaddressed)).display_logits, original,
    )


def test_moe_ordered_uses_native_tokens_router_auxiliary_and_hidden_mask():
    torch.manual_seed(111)
    model = ILLaDACIDAdapter(TinyLLaDAMoEBackbone(), ordered_config())
    batch = _batch()
    batch.display_ids.fill_(model.mask_token_id)
    batch.display_ids[:, -1] = model.eos_token_id
    batch.thought_ids = torch.full((1, 2, 4), model.mask_token_id)
    batch.percept_ids = torch.tensor([[[7, 8, -1]]])
    batch.percept_thought_mask = torch.tensor([[[True], [False]]])
    batch.percept_display_mask = torch.ones(1, 4, 1, dtype=torch.bool)
    output = model(batch)
    assert model.mask_token_id == 63 and model.eos_token_id == 62
    assert output.display_logits.shape == (1, 4, 64)
    assert output.thought_token_slots.tolist() == [[0, 0]]
    assert output.thought_ids[0, 0].tolist() == [7, 8, 62, 63]
    assert output.auxiliary_loss is not None and torch.isfinite(output.auxiliary_loss)
    (output.auxiliary_loss + output.display_logits.mean()).backward()
    assert model.backbone.decoder.gate.weight.grad is not None
    assert model.backbone.decoder.layers[0].self_attn._cid_key_padding_mask.all()
    model.set_backbone_trainable(False)
    assert model(batch).auxiliary_loss is None


def test_converted_minicpm_native_forward_equivalence_with_padding():
    # The published MiniCPM5 Stage0 checkpoint is this Llama-layout class.
    from test_diffusion_hf import CIDDiffusionForMaskedLM, tiny_config

    torch.manual_seed(114)
    backbone = CIDDiffusionForMaskedLM(tiny_config()).eval()
    adapter = ILLaDACIDAdapter(backbone, ordered_config()).eval()
    inputs = torch.tensor([[2, 5, 32, 1], [4, 6, 32, 9]])
    mask = torch.tensor([[True, True, True, True], [True, True, True, False]])
    positions = torch.arange(4).expand(2, -1)
    with torch.no_grad():
        native = backbone(input_ids=inputs, attention_mask=mask, position_ids=positions).logits
        hidden, auxiliary_loss = adapter.forward_backbone(
            adapter.input_embeddings(inputs), mask, positions,
        )
        torch.testing.assert_close(adapter.output_embeddings(hidden), native)
        assert auxiliary_loss is None
        # Changing a masked key cannot change other outputs.
        changed = inputs.clone()
        changed[1, 3] = 7
        other, _ = adapter.forward_backbone(adapter.input_embeddings(changed), mask, positions)
        torch.testing.assert_close(hidden[1, :3], other[1, :3])


def test_generic_ordered_legacy_heads_migration_is_explicit(tmp_path):
    from test_training import TinyTokenizer, make_adapter

    from cid.model.training import (
        CIDTrainer,
        CIDTrainerConfig,
        ILLaDATrajectoryTensorizer,
        load_cid_adapter_checkpoint,
    )

    old = make_adapter(seed=115)
    tokenizer = TinyTokenizer()
    trainer = CIDTrainer(
        old, ILLaDATrajectoryTensorizer(old, tokenizer), CIDTrainerConfig(),
    )
    path = tmp_path / "legacy.pt"
    trainer.save_checkpoint(path)
    new = ILLaDACIDAdapter(
        old.backbone, replace(
            old.config, backbone_protocol="cid-ordered",
            display_initialization="preallocated", thought_tokens=4,
        ), freeze_backbone=True,
    )
    before = new.native_joint.positions.detach().clone()
    with pytest.raises(ValueError, match="configuration"):
        load_cid_adapter_checkpoint(new, path, tokenizer=tokenizer)
    with pytest.warns(RuntimeWarning, match="heads only"):
        state = load_cid_adapter_checkpoint(
            new, path, tokenizer=tokenizer, allow_ordered_warmstart=True,
        )
    assert state.optimizer_steps == 0
    for name, value in old.output_heads.state_dict().items():
        if name in dict(old.output_heads.named_parameters()):
            torch.testing.assert_close(new.output_heads.state_dict()[name], value)
    torch.testing.assert_close(new.native_joint.positions, before)



def test_gradient_norm_and_clip_on_older_torch(monkeypatch):
    from cid.model.training import _clip_gradients_with_total_norm, _gradient_total_norm

    monkeypatch.delattr(torch.nn.utils, "get_total_norm", raising=False)
    monkeypatch.delattr(torch.nn.utils, "clip_grads_with_norm_", raising=False)
    a = torch.nn.Parameter(torch.zeros(2))
    b = torch.nn.Parameter(torch.zeros(1))
    a.grad = torch.tensor([3.0, 4.0])
    b.grad = torch.tensor([12.0])
    norm = _gradient_total_norm((a.grad, b.grad))
    torch.testing.assert_close(norm, torch.tensor(13.0))
    _clip_gradients_with_total_norm((a, b), 6.5, norm)
    torch.testing.assert_close(a.grad, torch.tensor([1.5, 2.0]))
    torch.testing.assert_close(b.grad, torch.tensor([6.0]))
    assert torch.isinf(_gradient_total_norm((torch.tensor([float("inf")]),)))
    assert _gradient_total_norm(()).item() == 0


def test_ordered_language_corruption_matches_noise_and_has_backbone_gradients():
    from test_stage_ab_language_mix import ToyTokenizer

    from cid.data import ThoughtTarget, TrajectoryExample
    from cid.model.losses import cid_loss
    from cid.model.training import CIDTrainer, CIDTrainerConfig, ILLaDATrajectoryTensorizer

    adapter = ILLaDACIDAdapter(TinyILLaDABackbone(), ordered_config(), freeze_backbone=False)
    tokenizer = ToyTokenizer()
    tensorizer = ILLaDATrajectoryTensorizer(adapter, tokenizer)
    example = TrajectoryExample(
        example_id="language_sft:test", prompt="Tell me", target_display="abcdefgh",
        metadata={"cid_language_sft": True},
    )
    for timestep in (0.25, 1.0):
        sample = tensorizer.tensorize(
            example, -1, timestep=timestep, generator=torch.Generator().manual_seed(102),
        )
        assert torch.all(sample.batch.display_noise == timestep)
        ids = sample.batch.display_ids
        if timestep == 1.0:
            assert torch.all(ids[:, :-1] == adapter.mask_token_id)
            assert torch.all(ids[:, -1] == adapter.eos_token_id)
        else:
            assert torch.any(
                (ids[:, :-1] != adapter.mask_token_id) & (ids[:, :-1] != adapter.eos_token_id)
            )
        output = adapter(sample.batch)
        loss = cid_loss(output, sample.targets)
        assert loss.total.detach().isfinite()
        assert loss.total.detach() > 0
        loss.total.backward()
        assert adapter.backbone.decoder.projection.weight.grad is not None
        assert adapter.backbone.decoder.projection.weight.grad.abs().sum() > 0
        assert not any(
            p.grad is not None for n, p in adapter.named_parameters() if "need_head" in n
        )
        adapter.zero_grad(set_to_none=True)

    # Ordinary bootstrap still starts in the previously established all-MASK
    # state at noise 1, regardless of sampled augmentation timestep.
    ordinary = replace(
        example, example_id="cid:test", metadata={},
        thought_targets=(ThoughtTarget(step=0, slot=0, cell_id="c", semantic_text="Think"),),
    )
    initial = tensorizer.tensorize(
        ordinary, -1, timestep=0.25, generator=torch.Generator().manual_seed(102),
    )
    assert torch.all(initial.batch.display_noise == 1)
    assert initial.batch.display_ids.eq(adapter.eos_token_id).sum() == 1
    assert torch.all(
        initial.batch.display_ids.masked_select(initial.batch.display_ids.ne(adapter.eos_token_id))
        == adapter.mask_token_id
    )

    trainer = CIDTrainer(adapter, tensorizer, CIDTrainerConfig(seed=102))
    trainer.generator.manual_seed(102)
    base = [trainer._sample_timestep() for _ in range(1024)]
    trainer.generator.manual_seed(102)
    mixture = [trainer._sample_timestep(language_sft=True) for _ in range(1024)]
    assert 0.45 < mixture.count(1.0) / len(mixture) < 0.55
    expected = [1.0 if x < 0.525 else 0.05 + 2.0 * (x - 0.525) for x in base]
    assert mixture == pytest.approx(expected)
