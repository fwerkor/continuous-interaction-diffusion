from __future__ import annotations

from dataclasses import replace
from importlib import import_module

import pytest

torch = pytest.importorskip("torch")
lfm = import_module("test_lfm_adapter")
native = import_module("test_native_joint")
training = import_module("test_training")


def _ordered():
    torch.manual_seed(7)
    return lfm.LFMCIDAdapter(
        lfm.TinyLFMBackbone(),
        lfm.ILLaDACIDConfig(
            max_thought_slots=8, max_display_tokens=64, semantic_head_version=2,
            backbone_protocol="lfm-native", thought_tokens=8,
        ),
    )


class Tokenizer(training.TinyTokenizer):
    chat_template = "native"
    mask_token_id = 16
    eos_token_id = 7
    all_special_ids = [2, 7, 16]

    def __len__(self):
        return 64

    def encode(self, text, *, add_special_tokens=False):
        return [17 + ord(c) % 44 for c in text]

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        return messages[0]["content"]


def test_live_ordered_tokens_share_one_forward_and_ignore_free_and_retired_slots():
    from cid.lifecycle import MODELED_LIFECYCLES
    from cid.state import CellLifecycle

    model = _ordered().eval()
    b = native._batch()
    b.thought_ids = torch.tensor([[[18, 19, 7, 16, 16, 16, 16, 16], [44] * 8]])
    b.lifecycle_features = torch.zeros(1, 2, len(MODELED_LIFECYCLES))
    b.lifecycle_features[0, 1, MODELED_LIFECYCLES.index(CellLifecycle.RETIRED)] = 1
    b.slot_occupancy.fill_(1)
    b.percept_ids = torch.tensor([[[36, 37, -1], [57, 58, -1]]])
    b.percept_thought_mask = torch.tensor([[[True, False], [False, True]]])
    b.percept_memory = torch.zeros(1, 2, model.d_model)
    out = model(b)
    observed = model.hidden_backbone().last_inputs_embeds
    assert observed.size(1) == 1 + 3 + 2 + 3 + 3
    torch.testing.assert_close(observed[0, 1:3], model.input_embeddings.weight[[18, 19]])
    torch.testing.assert_close(observed[0, 4:6], model.input_embeddings.weight[[36, 37]])
    assert out.thought_ids[0, 0].tolist() == [36, 37, 7, 16, 16, 16, 16, 16]
    assert out.thought_token_slots.tolist() == [[0, 0]]
    assert (out.thought_ids[0, 1] == 16).all()
    b.percept_ids[0, 1] = 39
    b.thought_ids[0, 1] = 40
    torch.testing.assert_close(model(b).display_logits, out.display_logits)
    out.display_logits[0, 0, 12].backward()
    assert model.native_joint.positions.grad.norm() > 0
    b.slot_occupancy.zero_()
    empty = model(b)
    assert empty.thought_token_logits.numel() == 0
    assert model.hidden_backbone().last_inputs_embeds.size(1) == 6


def test_autonomous_rollout_never_takes_detail_from_teacher():
    from cid.model.losses import cid_loss
    from cid.model.training import (
        CIDTrainer,
        CIDTrainerConfig,
        ILLaDATrajectoryTensorizer,
        collate_training_steps,
    )

    base = training.make_trajectory()
    example = replace(base, source_descriptors=(), binding_targets=(), grounding_targets=())
    model = _ordered()
    tokenizer = Tokenizer()
    tensorizer = ILLaDATrajectoryTensorizer(model, tokenizer)
    sample = tensorizer.tensorize(example, source_step=0)
    changed = replace(
        example, thought_targets=tuple(
            replace(t, semantic_text="Changed next target.") if t.step == 1 else t
            for t in example.thought_targets
        )
    )
    gen = torch.Generator().manual_seed(19)
    first = tensorizer.tensorize(example, source_step=0, generator=gen)
    other = tensorizer.tensorize(changed, source_step=0, generator=gen.manual_seed(19))
    assert torch.equal(first.batch.thought_ids, other.batch.thought_ids)
    assert not torch.equal(first.targets.thought_labels, other.targets.thought_labels)
    batch = collate_training_steps((sample,), pad_token_id=1)
    out = model(batch.batch)
    loss = cid_loss(out, batch.targets)
    loss.thought.backward()
    assert model.native_joint.positions.grad.norm() > 0
    out.allocation_logits.detach().fill_(-10)
    out.thought_ids[0, 0] = torch.tensor([34, 35, 7, 16, 16, 16, 16, 16])
    trainer = CIDTrainer(model, tensorizer, CIDTrainerConfig())
    state = trainer._rollout_state_from_prediction(
        sample, batch, out, example=example, batch_index=0
    )
    rollout = tensorizer.tensorize(example, source_step=0, rollout_state=state)
    assert torch.equal(rollout.batch.thought_ids, out.thought_ids)
    assert not torch.equal(rollout.batch.thought_ids, sample.targets.thought_labels)


@pytest.mark.parametrize("capacity", [1, 8])
def test_runtime_materialization_preserves_written_tokens(capacity):
    from cid.contracts import ModelContext
    from cid.model.materialize import CIDMaterializer
    from cid.model.policy import ILLaDAContextTensorizer
    from cid.state import CognitiveField, DisplayCanvas, FactStore

    model = _ordered().eval()
    field, _ = CognitiveField.empty(capacity=capacity, width=model.d_model).allocate()
    ctx = ModelContext(
        facts=FactStore().snapshot(), thought=field,
        display=DisplayCanvas.initial_preallocated(length=8, mask_token_id=16, eos_token_id=7),
        sources=(), percepts=(), step=0, prompt="hello",
    )
    tensorize = ILLaDAContextTensorizer(model, Tokenizer())
    batch = tensorize(ctx)
    out = model(batch)
    out.allocation_logits.detach().fill_(-100)
    update = CIDMaterializer().materialize(
        out, ctx, display_token_ids=ctx.display.token_ids,
    )
    actual = tensorize(replace(ctx, thought=update.thought))
    assert torch.equal(actual.thought_ids, out.thought_ids)
