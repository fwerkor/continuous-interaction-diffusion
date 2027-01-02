from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from cid.data import DISPLAY_UNKNOWN_MARKER, BindingTarget, ExternalEvent, TrajectoryExample
from cid.model.native_need_route import NativeNeedRouteIndex
from cid.model.training import CIDRolloutWindow, shard_rollout_windows


def _fixture(tmp_path, mode="positive_pending_audit"):
    unknown = "Decision: " + DISPLAY_UNKNOWN_MARKER
    example = TrajectoryExample(
        example_id="train:audit",
        prompt="Verify",
        target_display="Decision: disabled.",
        source_descriptors=(
            {"name": "authority", "description": "authority"},
            {"name": "audit", "description": "audit"},
        ),
        events=(
            ExternalEvent("authority", "disabled", 2, arguments={"key": "x"}),
            ExternalEvent("audit", "disabled", 4, arguments={"key": "x"}),
        ),
        binding_targets=(
            BindingTarget("authority", "authority", 1, 1, arguments={"key": "x"}),
            BindingTarget("audit", "audit", 3, 3, arguments={"key": "x"}),
        ),
    )
    positive = mode == "positive_pending_audit"
    entry = {
        "id": example.example_id,
        "mode": mode,
        "source_step": 2,
        "supervision_step": 3,
        "oracle_future_values_included": False,
        "target_has_unknown": positive,
        "target_completed": not positive,
        "target_display_sha256": hashlib.sha256(
            json.dumps(unknown, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
        ).hexdigest(),
        "receipt": {
            "work_key": 'authority:{"key":"x"}',
            "version": None,
            "scheduled_step": 2,
            "runtime_step": 2,
        },
        "pending_need": {
            "source": "audit",
            "need_id": "audit",
            "first_need_step": 3,
            "executable_step": 3,
            "arguments": {"key": "x"},
        }
        if positive
        else None,
    }
    if mode == "negative_available_unnecessary_teacher":
        entry["receipt"] = None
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
    course = SimpleNamespace(sha256="course", selected_weight_sha="parent")
    return example, unknown, entry, data, p, course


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
