from __future__ import annotations

# ruff: noqa: E402  # Optional torch checked before neural imports.
import json
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from test_lfm_adapter import TinyLFMBackbone
from test_stage_ab_language_mix import ToyTokenizer

from cid.data import DISPLAY_UNKNOWN_MARKER, TrajectoryExample, index_training_jsonl
from cid.model.encoding import ILLaDATextEncoder
from cid.model.illada import ILLaDACIDConfig
from cid.model.lfm import LFMCIDAdapter
from cid.model.losses import cid_loss
from cid.model.training import (
    CIDRolloutBindingRoute,
    CIDRolloutState,
    ILLaDATrajectoryTensorizer,
    trajectory_rollout_windows,
    trajectory_transitions,
)
from scripts.build_thought_dependency_pairs import build, example


class NativeTestTokenizer(ToyTokenizer):
    chat_template = "native-test"
    eos_token_id = 7
    all_special_ids = (0, 7, 16)

    def __len__(self):
        return 64

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True):
        return "User: " + messages[0]["content"] + "\nAssistant: "


def test_counterfactual_pairs_require_thought_to_distinguish_display() -> None:
    left = TrajectoryExample.from_dict(example(1, 204, 0, 147, split="train", other=21347))
    right = TrajectoryExample.from_dict(example(1, 204, 1, 21347, split="train", other=147))
    assert left.prompt == right.prompt
    assert left.target_display != right.target_display
    assert left.thought_targets[1].semantic_text != right.thought_targets[1].semantic_text
    assert left.display_targets[0].text == DISPLAY_UNKNOWN_MARKER
    for source in (left, right):
        assert source.metadata["native_full_display_by_step"]["1"] == source.target_display

    tensorizer = make_native_tensorizer()
    adapter = tensorizer.adapter
    paired_steps = []
    for trajectory in (left, right):
        with pytest.raises(ValueError, match="bootstrap and autonomous rollout"):
            tensorizer.tensorize(trajectory, -1, timestep=1.0)
        with pytest.raises(ValueError, match="bootstrap and autonomous rollout"):
            tensorizer.tensorize(trajectory, 0, timestep=1.0, rollout_state=object())
        conditioned = tensorizer.tensorize(
            trajectory, 0, timestep=0.5, generator=torch.Generator().manual_seed(24)
        )
        paired_steps.append(conditioned)
        assert conditioned.batch.slot_occupancy[0].sum().item() == 2.0
        assert conditioned.targets.display_ids.ne(-100).any()
        assert conditioned.targets.thought_mask.any()
        out = adapter(conditioned.batch)
        loss = cid_loss(out, conditioned.targets)
        assert torch.isfinite(loss.total)
    assert torch.equal(paired_steps[0].batch.display_ids, paired_steps[1].batch.display_ids)


def make_native_tensorizer():
    adapter = LFMCIDAdapter(
        TinyLFMBackbone(),
        ILLaDACIDConfig(
            max_thought_slots=8,
            max_display_tokens=96,
            display_canvas_tokens=16,
            interaction_architecture="identity-preserving",
            backbone_protocol="lfm-native",
            semantic_head_version=2,
        ),
        freeze_backbone=True,
    )
    tokenizer = NativeTestTokenizer()
    return ILLaDATrajectoryTensorizer(
        adapter, tokenizer, text_encoder=ILLaDATextEncoder(adapter, tokenizer)
    )


def test_generated_pairs_have_reciprocal_complete_references(tmp_path):
    output = tmp_path / "pairs.jsonl"
    build(output, count=8, seed=23, split="train")
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        assert left["prompt"] == right["prompt"]
        assert left["metadata"]["native_counterfactual_by_step"]["1"] == right["target_display"]
        assert right["metadata"]["native_counterfactual_by_step"]["1"] == left["target_display"]
        assert left["target_display"] != right["target_display"]


def test_conditional_fixtures_never_enter_autonomous_windows(tmp_path):
    from cid.cli import _select_end_to_end_validation_examples
    from scripts.build_cid_dataset_v13 import pair_example

    rows = [
        example(1, 204, 0, 147, split="train", other=284),
        example(1, 204, 1, 284, split="train", other=147),
        pair_example(1, 2, 0, 147, 284, "train"),
    ]
    # Legacy rows must be protected even without the explicit new marker.
    rows[0]["metadata"].pop("thought_conditioning")
    rows[0]["metadata"].pop("native_counterfactual_by_step")
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    examples = tuple(TrajectoryExample.from_dict(row) for row in rows)
    indexed = index_training_jsonl(path)
    for source in (examples, indexed):
        for horizon in (1, 3):
            windows = trajectory_rollout_windows(source, max_horizon=horizon)
            conditional = [
                w
                for w in windows
                if w.example.example_id
                in {
                    examples[0].example_id,
                    examples[1].example_id,
                }
            ]
            assert len(conditional) == 2
            assert all(w.source_steps == (0,) for w in conditional)
            assert any(-1 in w.source_steps for w in windows if w not in conditional)
    assert [step for ex, step in trajectory_transitions(examples) if ex in examples[:2]] == [0, 0]
    assert _select_end_to_end_validation_examples(examples, 10) == (examples[2],)


def test_legacy_fixture_never_reveals_reference_answer():
    tensorizer = make_native_tensorizer()
    for value in (147, 284):
        raw = example(1, 204, 0, value, split="train")
        raw["metadata"].pop("thought_conditioning")
        row = TrajectoryExample.from_dict(raw)
        step = tensorizer.tensorize(
            row, 0, timestep=0.125, generator=torch.Generator().manual_seed(24)
        )
        assert step.batch.display_ids[:, :-1].eq(tensorizer.adapter.mask_token_id).all()
        assert step.batch.display_noise.eq(1).all()
        assert step.targets.display_ids.ne(-100).any()


def test_tool_counterfactual_needs_observation_before_fact_supervision():
    from scripts.build_cid_dataset_v13 import pair_example

    tensorizer = make_native_tensorizer()
    rows = tuple(
        TrajectoryExample.from_dict(pair_example(1, 2, variant, a, b, "train"))
        for variant, (a, b) in enumerate(((147, 284), (284, 147)))
    )

    def sample(row, source, **kwargs):
        return tensorizer.tensorize(row, source, timestep=1.0, **kwargs)

    boots = tuple(sample(row, -1) for row in rows)
    assert torch.equal(boots[0].batch.thought_semantic, boots[1].batch.thought_semantic)
    assert torch.equal(boots[0].targets.thought_semantic, boots[1].targets.thought_semantic)
    assert all(not boot.targets.display_ids.ne(-100).any() for boot in boots)
    teacher = sample(rows[0], 0)
    state = CIDRolloutState(
        thought_semantic=teacher.batch.thought_semantic.clone(),
        role_features=teacher.batch.role_features.clone(),
        uncertainty=teacher.batch.uncertainty.clone(),
        lifecycle_features=teacher.batch.lifecycle_features.clone(),
        slot_occupancy=teacher.batch.slot_occupancy.clone(),
        local_noise=teacher.batch.local_noise.clone(),
        display_ids=teacher.batch.display_ids.clone(),
        runtime_cell_ids=teacher.input_runtime_cell_ids,
        next_cell_serial=teacher.input_next_cell_serial,
    )
    missing = tuple(sample(row, 0, rollout_state=state) for row in rows)
    assert all(step.supervision_step == 0 for step in missing)
    assert all(not step.targets.display_ids.ne(-100).any() for step in missing)
    assert torch.equal(missing[0].targets.thought_semantic, missing[1].targets.thought_semantic)
    binding = rows[0].binding_targets[0]
    need = "runtime-need"
    routed = replace(
        state,
        active_binding_ids=(need,),
        executable_binding_ids=(need,),
        binding_routes=(
            CIDRolloutBindingRoute(
                need_id=need,
                source=binding.source,
                arguments=binding.arguments,
                target_cells=binding.target_cells,
                target_display=binding.target_display,
                replay_binding_id=binding.need_id,
            ),
        ),
    )
    observed = tuple(sample(row, 0, rollout_state=routed) for row in rows)
    assert all(step.supervision_step == 1 for step in observed)
    assert all(step.targets.display_ids.ne(-100).any() for step in observed)
    assert all(step.batch.percept_memory.shape[1] > 0 for step in observed)
