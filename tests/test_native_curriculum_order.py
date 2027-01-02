from collections import Counter
from types import SimpleNamespace as Sim

import pytest

from cid.model.native_curriculum_order import order_native_aux_prefix


def w(id, steps=(0,), group=None, aux=None, weight=1.0, padding=False):
    return Sim(
        example=Sim(example_id=id, metadata={"semantic_task_id": group} if group else {}),
        source_steps=steps,
        loss_weight=weight,
        is_language_sft=aux == "lang",
        native_revision_course=aux == "display",
        native_need_route=aux == "need",
        is_padding=padding,
    )


def call(v, d, n, r=2, lang=0.2):
    return order_native_aux_prefix(
        v, display_modes=d, need_modes=n, replay_transitions_per_aux=r, language_fraction=lang
    )


def test_complete_balanced_prefix_intact_groups_and_residual_order():
    v = [
        w("p1", (0, 1), "pair"),
        w("d1", aux="display", weight=0.5),
        w("p2", (0, 1), "pair"),
        w("l", aux="lang", weight=2),
        w("n1", aux="need", weight=0.5),
        w("d2", aux="display", weight=0.5),
        w("other", (0, 1, 2, 3), "single"),
        w("l", aux="lang", weight=2),
        w("d3", aux="display", weight=0.5),
        w("tail", (0, 1, 2, 3, 4, 5, 6, 7)),
        w("n2", aux="need", weight=0.5),
    ]
    d = {("d1", 0): "full", ("d2", 0): "full", ("d3", 0): "span"}
    n = {("n1", 0): "positive", ("n2", 0): "negative"}
    a = call(v, d, n)
    assert [id(x) for x in a] == [id(x) for x in call(v, d, n)]
    assert Counter(map(id, a)) == Counter(map(id, v))
    pos = {id(x): i for i, x in enumerate(a)}
    assert pos[id(v[2])] == pos[id(v[0])] + 1
    aa = [x.example.example_id for x in a if x.native_revision_course or x.native_need_route]
    assert aa == ["d1", "d3", "n2", "n1", "d2"]
    end = max(i for i, x in enumerate(a) if x.native_revision_course or x.native_need_route) + 1
    p = a[:end]
    assert (
        sum(
            len(x.source_steps)
            for x in p
            if not (x.native_revision_course or x.native_need_route or x.is_language_sft)
        )
        >= 10
    )
    remaining = {id(x) for x in a[end:]}
    assert list(map(id, a[end:])) == [id(x) for x in v if id(x) in remaining]


def test_partial_source_mode_rejects_missing_duplicate_padding_and_not_enough_replay():
    v = [w("a", (0, 1)), w("d", aux="display")]
    d = {("d", 0): "full"}
    for vv, dd, nn in [
        (v, {}, {}),
        (v, {**d, ("missing", 0): "full"}, {}),
        (v + [v[1]], d, {}),
        (v + [w("pad", padding=True)], d, {}),
    ]:
        with pytest.raises(ValueError):
            call(vv, dd, nn, lang=0)
    with pytest.raises(ValueError):
        call(v, d, {}, r=3, lang=0)
    with pytest.raises(ValueError):
        call(v, d, {}, lang=0.2)


def test_zero_language_nominal_retains_unused_language_in_residual():
    a, b, lang_window = w("a", (0, 1)), w("d", aux="display"), w("l", aux="lang")
    v = [lang_window, b, a]
    got = call(v, {("d", 0): "span"}, {}, lang=0)
    assert got == (a, b, lang_window)


def test_mode_order_preserves_each_queue_and_no_randomness():
    d = [w(f"d{i}", aux="display") for i in range(10)]
    n = [w(f"n{i}", aux="need") for i in range(3)]
    r = [w(str(i), (0, 1)) for i in range(13)]
    v = d + r + n
    dm = {(x.example.example_id, 0): "full" if i < 8 else "span" for i, x in enumerate(d)}
    nm = {(x.example.example_id, 0): "positive" if i < 2 else "negative" for i, x in enumerate(n)}
    got = call(v, dm, nm, lang=0)
    aux = [x.example.example_id for x in got if x.native_revision_course or x.native_need_route]
    assert aux[:4] == ["d0", "d8", "n2", "n0"] and aux[4:7] == ["d1", "d9", "n1"]


def test_real_canonical_shard_recompute_preserves_order_and_step_estimate():
    from cid.data import TrajectoryExample
    from cid.model.training import (
        CIDRolloutWindow,
        shard_rollout_windows,
        stage_b_consumed_windows_by_bucket,
        stage_b_optimizer_steps_per_epoch,
    )

    def window(name, length=1, *, auxiliary=None, group=None):
        return CIDRolloutWindow(
            TrajectoryExample(
                example_id=name,
                prompt="p",
                target_display="a",
                metadata={"semantic_task_id": group} if group else {},
            ),
            tuple(range(length)),
            loss_weight=0.5 if auxiliary else 1.0,
            native_revision_course=auxiliary == "display",
            native_need_route=auxiliary == "need",
            is_language_sft=auxiliary == "language",
        )

    source = (
        window("p1", 3, group="pair"),
        window("p2", 3, group="pair"),
        window("q1", 4, group="q"),
        window("p3", 2, group="pair"),
        window("tail", 3),
        window("d", auxiliary="display"),
        window("n", auxiliary="need"),
        window("lang", auxiliary="language"),
    )
    dm = {("d", 0): "stable-boundary"}
    nm = {("n", 0): "positive_pending_audit"}

    def canonical():
        return shard_rollout_windows(
            source,
            world_size=1,
            rank=0,
            seed=7,
            epoch=1,
            shuffle=True,
            micro_batch_size=1,
            portable_bucket_order=True,
            balanced_bucket_order=True,
        )

    can = canonical()
    first = call(can, dm, nm)
    recomputed = call(canonical(), dm, nm)
    assert first == recomputed and Counter(map(id, first)) == Counter(map(id, can))
    cut = 5
    assert first[cut:] == recomputed[cut:]
    prefix_counts = stage_b_consumed_windows_by_bucket(
        source,
        first,
        local_windows_seen=cut,
        world_size=1,
    )
    assert sum(prefix_counts.values()) == cut
    args = dict(
        world_size=1,
        micro_batch_size=1,
        gradient_accumulation_steps=3,
        portable_bucket_order=True,
        balanced_bucket_order=True,
    )
    assert stage_b_optimizer_steps_per_epoch(source, **args) == stage_b_optimizer_steps_per_epoch(
        first, **args
    )


def test_prefix_partial_resume_is_checkpoint_bound(tmp_path):
    from cid.model.native_curriculum_order import (
        native_prefix_dataset_identity,
        native_prefix_resume_state,
        validate_native_prefix_resume,
    )

    settings = dict(replay_ratio=2, language_fraction=0.0, expected_order_sha=None,
                    seed=7, no_shuffle=False)
    identity = native_prefix_dataset_identity("base", **settings)
    assert identity != native_prefix_dataset_identity("base", **dict(settings, seed=8))
    assert identity != native_prefix_dataset_identity("base", **dict(settings, no_shuffle=True))
    state = native_prefix_resume_state("a" * 64, 5)
    assert list(tmp_path.iterdir()) == []
    validate_native_prefix_resume("a" * 64, 5, state)
    validate_native_prefix_resume("a" * 64, 0, None)
    for order, offset, saved in [
        ("b" * 64, 5, state), ("a" * 64, 6, state),
        ("a" * 64, 5, None), ("a" * 64, 5, {}),
    ]:
        with pytest.raises(ValueError, match="checkpoint order or local-window offset"):
            validate_native_prefix_resume(order, offset, saved)
