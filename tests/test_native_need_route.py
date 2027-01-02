from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from cid.data import (
    DISPLAY_UNKNOWN_MARKER,
    BindingTarget,
    DisplayTarget,
    ExternalEvent,
    TrajectoryExample,
)
from cid.model.native_need_route import NativeNeedRouteIndex
from cid.model.training import CIDRolloutWindow, shard_rollout_windows


def _fixture(tmp_path, mode="positive_pending_audit"):
    positive = mode == "positive_pending_audit"
    target = "Decision: " + DISPLAY_UNKNOWN_MARKER if positive else "Decision: disabled."
    sources = (
        {"name": "authority", "description": "authority"},
        {"name": "audit", "description": "audit"},
    )
    authority = ExternalEvent("authority", "disabled", 2, arguments={"key": "x"})
    audit = ExternalEvent("audit", "disabled", 4, arguments={"key": "x"})
    authority_need = BindingTarget(
        "authority", "authority", 1, 1, arguments={"key": "x"}, owner_cell_id="answer"
    )
    audit_need = BindingTarget(
        "audit", "audit", 3, 3, arguments={"key": "x"}, owner_cell_id="confirm"
    )
    unnecessary = mode == "negative_available_unnecessary_teacher"
    example = TrajectoryExample(
        example_id="train:audit",
        prompt="Verify",
        target_display="Decision: disabled.",
        source_descriptors=sources if positive or unnecessary else sources[:1],
        events=(authority, audit) if positive else () if unnecessary else (authority,),
        binding_targets=(authority_need, audit_need)
        if positive
        else ()
        if unnecessary
        else (authority_need,),
        display_targets=(DisplayTarget(step=2, text=target), DisplayTarget(step=3, text=target)),
        metadata={
            "training_mode": "tools_available_unnecessary" if unnecessary else "tool_required"
        },
    )
    entry = {
        "id": example.example_id,
        "mode": mode,
        "source_step": 2,
        "supervision_step": 3,
        "oracle_future_values_included": False,
        "target_has_unknown": positive,
        "target_completed": not positive,
        "target_display_sha256": hashlib.sha256(
            json.dumps(target, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest(),
        "receipt": {
            "work_key": 'authority:{"key":"x"}',
            "version": None,
            "scheduled_step": 2,
            "runtime_step": 2,
        }
        if not unnecessary
        else None,
        "pending_need": {
            "source": "audit",
            "need_id": "audit",
            "first_need_step": 3,
            "executable_step": 3,
            "arguments": {"key": "x"},
            "owner_cell_id": "confirm",
        }
        if positive
        else None,
    }
    data = {
        "format": "cid-native-need-route-index-v1",
        "source_train_sha256": "train",
        "sidecar_sha256": "course",
        "selected_parent_weight_sha256": "parent",
        "counts": {mode: 1},
        "entries": [entry],
    }
    p = tmp_path / "need-index.json"
    p.write_text(json.dumps(data))
    stable = {
        "phase": "steady",
        "mode": "stable-boundary",
        "stable_verified": True,
        "final_display_exact": True,
        "raw_ids": [3, 4, 91, 7],
        "reference_ids": [3, 4, 91, 92],
        "boundary_start": 2,
        "target_text_sha": hashlib.sha256(target.encode()).hexdigest(),
        "receipts": [entry["receipt"]],
    }
    course = SimpleNamespace(
        sha256="course",
        selected_weight_sha="parent",
        eos_id=7,
        entries={(example.example_id, 2): stable},
    )
    return example, target, entry, data, p, course


def _load(p, course, **kwargs):
    return NativeNeedRouteIndex(
        p,
        expected_sha=hashlib.sha256(p.read_bytes()).hexdigest(),
        training_sha="train",
        revision_course=course,
        **kwargs,
    )


def _targets(positive):
    return SimpleNamespace(
        need_targets=torch.tensor([1 if positive else 0]),
        source_targets=torch.tensor([1 if positive else -100]),
        convergence_targets=torch.tensor([0.0]),
        display_ids=torch.tensor([[1, 2, 3]]),
        display_answer_ids=torch.tensor([[1]]),
        display_answer_position_mask=torch.tensor([[True]]),
    )


@pytest.mark.parametrize(
    "mode",
    ("positive_pending_audit", "negative_completed_once", "negative_available_unnecessary_teacher"),
)
def test_control_auxiliary_does_not_repeat_display_loss(tmp_path, mode):
    ex, unknown, _, _, p, c = _fixture(tmp_path, mode)
    idx = _load(p, c, weight=0.5)
    (window,) = idx.exposure_windows((ex,))
    assert window.native_need_route and not window.native_revision_course
    assert window.loss_weight == 0.5 and window.source_steps == (2,)
    positive = mode == "positive_pending_audit"
    t = _targets(positive)
    old_need = t.need_targets.clone()
    old_src = t.source_targets.clone()
    history = () if mode == "negative_available_unnecessary_teacher" else (("authority", 2),)
    idx.apply(ex, 2, 3, unknown, t, observed_binding_ids=(), binding_observation_steps=history)
    assert t.display_ids.eq(-100).all()
    assert t.display_answer_ids is None and t.display_answer_position_mask is None
    assert torch.equal(t.need_targets, old_need) and torch.equal(t.source_targets, old_src)
    assert idx.counts == {mode: 1}
    assert idx.source_labels == {mode: int(positive)}


def test_pending_audit_requires_causal_receipt_and_future_audit(tmp_path):
    from dataclasses import replace

    ex, unknown, entry, data, p, c = _fixture(tmp_path)
    idx = _load(p, c)
    for observed, history, mutated in (
        (("audit",), (("authority", 2),), ex),
        ((), (), ex),
        (
            (),
            (("authority", 2),),
            replace(ex, events=(ex.events[0], replace(ex.events[1], arrival_step=3))),
        ),
    ):
        with pytest.raises(ValueError, match="verified causal state"):
            idx.apply(
                mutated,
                2,
                3,
                unknown,
                _targets(True),
                observed_binding_ids=observed,
                binding_observation_steps=history,
            )
    assert not idx.counts
    entry["oracle_future_values_included"] = True
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="invalid native Need"):
        _load(p, c)


def test_need_index_lineage_and_three_same_weight_buckets(tmp_path):
    ex, _, _, _, p, c = _fixture(tmp_path)
    with pytest.raises(ValueError, match="verified training lineage"):
        _load(p, SimpleNamespace(sha256="other", selected_weight_sha="parent"))
    idx = _load(p, c)
    (need,) = idx.exposure_windows((ex,))
    display = CIDRolloutWindow(ex, (2,), loss_weight=0.25, native_revision_course=True)
    ordinary = CIDRolloutWindow(ex, (2,), loss_weight=0.25)
    with pytest.raises(ValueError):
        CIDRolloutWindow(ex, (2,), native_revision_course=True, native_need_route=True)
    for rank in range(2):
        shard = shard_rollout_windows(
            (display, need, ordinary),
            world_size=2,
            rank=rank,
            seed=0,
            epoch=1,
            micro_batch_size=1,
            shuffle=False,
            portable_bucket_order=True,
        )
        assert len(shard) == 3
        assert len({(x.native_need_route, x.native_revision_course) for x in shard}) == 3
        assert all(x.is_padding == (rank == 1) for x in shard)


def test_authority_receipt_at_target_step_is_rejected(tmp_path):
    from dataclasses import replace

    ex, target, entry, data, p, c = _fixture(tmp_path)
    ex = replace(ex, events=(replace(ex.events[0], arrival_step=3), ex.events[1]))
    entry["receipt"]["scheduled_step"] = entry["receipt"]["runtime_step"] = 3
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="verified causal state"):
        _load(p, c).apply(
            ex,
            2,
            3,
            target,
            _targets(True),
            observed_binding_ids=(),
            binding_observation_steps=(("authority", 3),),
        )


@pytest.mark.parametrize(
    "mode", ("negative_completed_once", "negative_available_unnecessary_teacher")
)
def test_negative_rejects_pending_positive_trajectory(tmp_path, mode):
    from dataclasses import replace

    positive, _, _, _, _, _ = _fixture(tmp_path)
    ex, target, _, _, p, c = _fixture(tmp_path, mode)
    contaminated = replace(ex, events=positive.events, binding_targets=positive.binding_targets)
    hist = (("authority", 2),) if mode == "negative_completed_once" else ()
    with pytest.raises(ValueError, match="negative"):
        _load(p, c).apply(
            contaminated,
            2,
            3,
            target,
            _targets(False),
            observed_binding_ids=(),
            binding_observation_steps=hist,
        )


def test_positive_owner_cell_cannot_be_changed(tmp_path):
    ex, target, e, data, p, c = _fixture(tmp_path)
    e["pending_need"]["owner_cell_id"] = "wrong"
    p.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="verified causal state"):
        _load(p, c).apply(
            ex,
            2,
            3,
            target,
            _targets(True),
            observed_binding_ids=(),
            binding_observation_steps=(("authority", 2),),
        )
