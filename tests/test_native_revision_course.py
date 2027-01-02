from __future__ import annotations

import hashlib
import json

import pytest
import torch

from cid.data import ExternalEvent, TrajectoryExample
from cid.language_mix import _cid_window_token_budget
from cid.model.native_revision_course import NativeRevisionCourse
from cid.model.training import CIDRolloutWindow


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fixture(tmp_path, *, mode="stable-boundary"):
    example = TrajectoryExample(
        example_id="train:receipt", prompt="Read value", target_display="A.",
        events=(ExternalEvent("counter", 1, 2, version="v1"),),
    )
    entry = {
        "id": example.example_id, "source_step": 1, "supervision_step": 2,
        "mode": mode, "reference_ids": [3, 4, 91, 92], "boundary_start": 2,
        "raw_ids": [3, 4, 91, 7, 16, 7], "stable_verified": True,
        "phase": "steady", "final_display_exact": True,
        "target_text_sha": hashlib.sha256(example.target_display.encode()).hexdigest(),
        "receipts": [{"work_key": "counter:{}", "version": "v1",
                      "scheduled_step": 2, "actual_runtime_step": 2}],
    }
    data = {
        "format": "cid-native-revision-course-v1",
        "training_subset_sha": "train-sha",
        "parent_dcp": str(tmp_path / "parent"),
        "collection": {"release_weight_sha": "selected-parent-sha"},
        "mask_id": 16, "eos_id": 7, "entries": [entry],
    }
    p = tmp_path / "course.json"
    p.write_text(json.dumps(data))
    return example, entry, data, p


def _load(p, data, **extra):
    return NativeRevisionCourse(
        p, expected_sha=_sha(p), training_sha=data["training_subset_sha"],
        init_checkpoint=extra.pop("init_checkpoint", data["parent_dcp"]), **extra,
    )


def test_stable_boundary_keeps_body_and_uses_one_auxiliary_window(tmp_path):
    example, _, data, p = _fixture(tmp_path)
    course = _load(p, data, weight=.75)
    w, = course.exposure_windows((example,))
    assert w.native_revision_course and w.source_steps == (1,)
    assert not w.is_language_sft and w.loss_weight == .75
    with pytest.raises(ValueError, match="one-step"):
        CIDRolloutWindow(example, (0, 1), native_revision_course=True)
    ref = torch.tensor([[3, 4, 91, 92]])
    canvas = torch.full((1, 8), 16)
    ids, labels, mode = course.render(
        example, 1, 2, ref, canvas, mask_id=16, eos_id=7, vocab_size=100,
    )
    assert mode == "stable-boundary"
    assert ids[0].tolist() == [3, 4, 16, 16, 16, 16, 16, 7]
    assert labels[0].tolist() == [-100, -100, 91, 92, -100, -100, -100, -100]
    assert course.counts == {"stable-boundary": 1}
    assert course.label_counts == {"stable-boundary": 2}
    assert course.render(
        example, 1, 1, ref, canvas, mask_id=16, eos_id=7, vocab_size=100
    ) is None


@pytest.mark.parametrize("mode", ("full", "span", "partial", "visible"))
def test_recovery_modes_preserve_transport_tail_and_correct_targets(tmp_path, mode):
    example, entry, data, p = _fixture(tmp_path, mode=mode)
    entry["raw_ids"] = [3, 3, 3, 4, 33, 7]
    p.write_text(json.dumps(data))
    course = _load(p, data)
    ref = torch.tensor([[3, 4, 91, 92]])
    canvas = torch.full((1, 8), 16)
    ids, labels, _ = course.render(
        example, 1, 2, ref, canvas, mask_id=16, eos_id=7, vocab_size=100,
    )
    assert ids[0,-1] == 7
    assert labels[0,4:].eq(-100).all()
    assert not labels.eq(16).any() and not labels.eq(7).any()
    assert all(a in (-100, b) for a,b in zip(labels[0,:4].tolist(), ref[0].tolist(), strict=True))
    if mode == "full":
        assert ids[0,:-1].eq(16).all()
        assert torch.equal(labels[:,:4], ref)
    if mode == "visible":
        assert ids[0,:5].tolist() == entry["raw_ids"][:-1]


def test_course_mismatch_or_unreceived_event_is_rejected(tmp_path):
    example, entry, data, p = _fixture(tmp_path)
    with pytest.raises(ValueError, match="SHA mismatch"):
        NativeRevisionCourse(p, expected_sha="wrong", training_sha="train-sha")
    with pytest.raises(ValueError, match="different training dataset"):
        NativeRevisionCourse(p, expected_sha=_sha(p), training_sha="other")
    with pytest.raises(ValueError, match="selected Stage B parent"):
        _load(p, data, init_checkpoint=tmp_path / "unrelated")
    with pytest.raises(ValueError, match="weight"):
        _load(p, data, weight=1.1)
    entry["receipts"][0]["actual_runtime_step"] = 1
    p.write_text(json.dumps(data))
    course = _load(p, data)
    with pytest.raises(ValueError, match="receipt lineage"):
        course.render(example, 1, 2, torch.tensor([[3, 4, 91, 92]]),
                      torch.full((1, 8), 16), mask_id=16, eos_id=7, vocab_size=100)


@pytest.mark.parametrize("launch_key", ("parent_portable_sha", "parent_selected_weight_sha"))
def test_explicit_continuation_provenance_and_checkpoint_files(tmp_path, launch_key):
    _, _, data, p = _fixture(tmp_path)
    launch = tmp_path / "stage1-launch.json"
    launch_data = {"parent_dcp": "parent", launch_key: "selected-parent-sha"}
    launch.write_text(json.dumps(launch_data))
    ck = tmp_path / "descendant"
    ck.mkdir()
    (ck / "distributed").mkdir()
    (ck / "distributed/model").write_bytes(b"weights")
    (ck / "metadata.json").write_bytes(b"metadata")
    proof = tmp_path / "export.json"
    proof.write_text(
        json.dumps({"checkpoint": str(ck), "weight_sha256": "child", "all_finite": True})
    )
    manifest = tmp_path / "lineage.json"
    manifest.write_text(
        json.dumps(
            {
                "format": "cid-native-revision-lineage-v1",
                "course_sha256": _sha(p),
                "selected_parent": data["parent_dcp"],
                "selected_weight_sha256": "selected-parent-sha",
                "checkpoint": str(ck),
                "stage1_launch_path": str(launch),
                "stage1_launch_sha256": _sha(launch),
                "export_provenance_path": str(proof),
                "export_provenance_sha256": _sha(proof),
                "checkpoint_weight_sha256": "child",
                "files": {
                    "distributed/model": _sha(ck / "distributed/model"),
                    "metadata.json": _sha(ck / "metadata.json"),
                },
            }
        )
    )
    course = _load(p, data, init_checkpoint=ck, lineage_path=manifest, lineage_sha=_sha(manifest))
    assert course.lineage_sha256 == _sha(manifest)
    original_manifest = json.loads(manifest.read_text())
    for bad in (
        {
            "parent_dcp": "parent",
            "parent_portable_sha": "selected-parent-sha",
            "parent_selected_weight_sha": "wrong",
        },
        {"parent_dcp": "parent"},
    ):
        launch.write_text(json.dumps(bad))
        updated = dict(original_manifest, stage1_launch_sha256=_sha(launch))
        manifest.write_text(json.dumps(updated))
        with pytest.raises(ValueError, match="launch did not select"):
            _load(p, data, init_checkpoint=ck, lineage_path=manifest, lineage_sha=_sha(manifest))
    launch.write_text(json.dumps(launch_data))
    manifest.write_text(json.dumps(original_manifest))
    proof.write_text(
        json.dumps({"checkpoint": str(ck), "weight_sha256": "wrong", "all_finite": True})
    )
    with pytest.raises(ValueError, match="export proof changed"):
        _load(p, data, init_checkpoint=ck, lineage_path=manifest, lineage_sha=_sha(manifest))
    proof.write_text(
        json.dumps({"checkpoint": str(ck), "weight_sha256": "child", "all_finite": True})
    )
    (ck / "extra").symlink_to(ck / "metadata.json")
    with pytest.raises(ValueError, match="symlinks"):
        _load(p, data, init_checkpoint=ck, lineage_path=manifest, lineage_sha=_sha(manifest))
    (ck / "extra").unlink()
    (ck / "distributed/model").write_bytes(b"not weights")
    with pytest.raises(ValueError, match="checkpoint SHA mismatch"):
        _load(p, data, init_checkpoint=ck, lineage_path=manifest, lineage_sha=_sha(manifest))
    # A same-course resume binds manifest identity without requiring the old DCP be reloaded.
    _load(p, data, resume="continuation", lineage_path=manifest, lineage_sha=_sha(manifest))


def test_auxiliary_reference_token_budget_counts_actual_duplicate_exposure(tmp_path):
    from test_stage_ab_language_mix import ToyTokenizer

    class NativeToyTokenizer(ToyTokenizer):
        chat_template = "toy"

        def apply_chat_template(self, messages, **kwargs):
            return "User: " + messages[0]["content"] + " Answer:"

    example, _, data, p = _fixture(tmp_path)
    course = _load(p, data)
    ordinary = CIDRolloutWindow(example, (1,))
    aux, = course.exposure_windows((example,))
    kw = dict(protocol="lfm-native", cid_data_path=None, cid_sha256="fixture",
              cache_dir=tmp_path / "cache")
    base = _cid_window_token_budget((ordinary,), NativeToyTokenizer(), **kw)
    mixed = _cid_window_token_budget((ordinary, aux), NativeToyTokenizer(), **kw)
    assert mixed == tuple(x * 2 for x in base)


@pytest.mark.parametrize("fault,value", (("phase","pre_final_event"),
    ("final_display_exact",False), ("raw_ids",[3,4,7,16,16,7])))
def test_stable_boundary_requires_actual_steady_exact_and_closure(tmp_path, fault, value):
    example, entry, data, p = _fixture(tmp_path)
    entry[fault] = value
    p.write_text(json.dumps(data))
    course = _load(p, data)
    with pytest.raises(ValueError, match="verified reply prefix"):
        course.render(example, 1, 2, torch.tensor([[3, 4, 91, 92]]),
                      torch.full((1, 8), 16), mask_id=16, eos_id=7, vocab_size=100)

def test_aux_and_normal_equal_weight_buckets_keep_distributed_padding_separate(tmp_path):
    import random
    from types import SimpleNamespace

    from cid.model.training import (
        CIDTrainer,
        shard_rollout_windows,
        stage_b_consumed_windows_by_bucket,
    )

    example, _, data, p = _fixture(tmp_path)
    course = _load(p, data)
    aux, = course.exposure_windows((example,))
    normal = CIDRolloutWindow(example, (1,), loss_weight=.25)
    shim = SimpleNamespace(config=SimpleNamespace(micro_batch_size=2),
                           shuffle_rng=random.Random(0))
    for preserve in (False, True):
        batches = CIDTrainer._rollout_microbatches(
            shim, (normal, aux), shuffle=False, preserve_order=preserve,
        )
        assert len(batches) == 2
        assert all(len({w.native_revision_course for w in group})==1 for group in batches)
    windows=(normal, aux)
    for rank in range(2):
        shard=shard_rollout_windows(windows, world_size=2,rank=rank,seed=0,epoch=0,
                                    shuffle=False,micro_batch_size=1,portable_bucket_order=True)
        assert len(shard)==2 and len({w.native_revision_course for w in shard})==2
        cursor=stage_b_consumed_windows_by_bucket(windows,shard,local_windows_seen=2,world_size=2)
        assert set(cursor)<= {f"1:{.25.hex()}",
                              f"1:{.25.hex()}:native_revision_course"}


def test_selected_parent_manifest_binds_cold_export_and_recursive_files(tmp_path):
    _, _, data, p = _fixture(tmp_path)
    ck = tmp_path / "parent"
    ck.mkdir()
    (ck / "distributed").mkdir()
    (ck / "distributed/weights").write_bytes(b"parent")
    proof = tmp_path / "cold-export.json"
    proof.write_text(json.dumps({"checkpoint": str(ck), "weight_sha256": "selected-parent-sha",
                                 "all_finite": True}))
    manifest = tmp_path / "selected-parent.json"
    manifest.write_text(json.dumps({
        "format": "cid-native-revision-lineage-v1", "mode":"selected-parent",
        "course_sha256": _sha(p), "selected_parent": str(ck),
        "selected_weight_sha256": "selected-parent-sha", "checkpoint": str(ck),
        "export_provenance_path":str(proof),"export_provenance_sha256":_sha(proof),
        "files":{"distributed/weights":_sha(ck/"distributed/weights")}}))
    _load(p,data,lineage_path=manifest,lineage_sha=_sha(manifest))
    (ck/"distributed/weights").write_bytes(b"wrong parent")
    with pytest.raises(ValueError, match="checkpoint SHA mismatch"):
        _load(p,data,lineage_path=manifest,lineage_sha=_sha(manifest))
