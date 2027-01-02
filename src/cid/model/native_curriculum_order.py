"""Deterministic, bounded, balanced early auxiliary exposures for native Stage B.

Only order existing windows. Caller enforces compact single-rank, micro-batch one,
no elastic resume, and binds settings to dataset identity. Recompute exact order
on same-world resume; never use it with an already shifted/padded canonical shard.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from cid.model.training import CIDRolloutWindow


def order_native_aux_prefix(
    windows: Sequence[CIDRolloutWindow],
    *,
    display_modes: Mapping[tuple[str, int], str],
    need_modes: Mapping[tuple[str, int], str],
    replay_transitions_per_aux: int,
    language_fraction: float,
) -> tuple[CIDRolloutWindow, ...]:
    """Interleave all distinct aux positions with intact ordinary semantic groups.

    Round robin across present (objective, mode) queues, preserving canonical
    positions within each mode. Before each auxiliary window draw whole ordinary
    groups until replay reaches the requested cumulative transition ratio. Draw
    language windows in canonical order to approximate its nominal loss mass—not
    example count. A final aux window is the unambiguous end of the early prefix;
    subsequent positions retain their exact relative canonical order. All input
    positions occur once, including duplicated language IDs if legitimately sampled.
    """
    if (
        not isinstance(replay_transitions_per_aux, int)
        or isinstance(replay_transitions_per_aux, bool)
        or replay_transitions_per_aux <= 0
    ):
        raise ValueError(
            "native aux replay transitions per auxiliary window must be a positive integer"
        )
    if not math.isfinite(language_fraction) or not 0.0 <= language_fraction < 1.0:
        raise ValueError("language nominal fraction must be in [0,1)")
    aux: dict[tuple[str, str], deque[int]] = defaultdict(deque)
    order_groups: dict[str, list[int]] = {}
    language: deque[int] = deque()
    seen_display: set[tuple[str, int]] = set()
    seen_need: set[tuple[str, int]] = set()
    for i, window in enumerate(windows):
        if window.is_padding:
            raise ValueError("native auxiliary prefix requires a non-padded canonical shard")
        if (
            not math.isfinite(window.loss_weight)
            or window.loss_weight <= 0
            or not window.source_steps
        ):
            raise ValueError("window must have finite positive mass and at least one transition")
        is_display = window.native_revision_course
        is_need = window.native_need_route
        if is_display or is_need:
            if (is_display and is_need) or window.is_language_sft or len(window.source_steps) != 1:
                raise ValueError(
                    "native auxiliary window must have one exclusive objective and transition"
                )
            key = (window.example.example_id, window.source_steps[0])
            mode_map = display_modes if is_display else need_modes
            seen = seen_display if is_display else seen_need
            if key in seen or key not in mode_map:
                raise ValueError(
                    "native auxiliary window must be uniquely bound to a validated mode entry"
                )
            mode = mode_map[key]
            if not isinstance(mode, str) or not mode:
                raise ValueError("native auxiliary mode must be a nonempty string")
            seen.add(key)
            aux[("display" if is_display else "need", mode)].append(i)
        elif window.is_language_sft:
            language.append(i)
        else:
            group = str(
                window.example.metadata.get("semantic_task_id") or window.example.example_id
            )
            order_groups.setdefault(group, []).append(i)
    if seen_display != set(display_modes) or seen_need != set(need_modes) or not aux:
        raise ValueError("native prefix requires exact coverage of all verified auxiliary entries")
    groups = deque(order_groups.values())
    aux_count = sum(len(q) for q in aux.values())
    available_replay = sum(len(windows[i].source_steps) for g in groups for i in g)
    if available_replay < aux_count * replay_transitions_per_aux:
        raise ValueError(
            "not enough ordinary replay transitions for requested early curriculum ratio"
        )
    if language_fraction > 0 and not language:
        raise ValueError("nonzero language fraction requires canonical language windows")

    positions: list[int] = []
    replay_transitions = 0
    nonlanguage_mass = 0.0
    language_mass = 0.0
    aux_seen = 0

    def mass(i: int) -> float:
        return windows[i].loss_weight * len(windows[i].source_steps)

    modes = sorted(aux)
    while modes:
        remaining: list[tuple[str, str]] = []
        for key in modes:
            i = aux[key].popleft()
            if aux[key]:
                remaining.append(key)
            goal = (aux_seen + 1) * replay_transitions_per_aux
            while replay_transitions < goal:
                group = groups.popleft()
                positions.extend(group)
                replay_transitions += sum(len(windows[j].source_steps) for j in group)
                nonlanguage_mass += sum(mass(j) for j in group)
            after_aux_mass = nonlanguage_mass + mass(i)
            language_target = after_aux_mass * language_fraction / (1.0 - language_fraction)
            # Canonical language order, choose next indivisible window only when
            # it brings weighted loss mass closer to the cumulative target.
            while language:
                next_mass = mass(language[0])
                if abs(language_mass + next_mass - language_target) > abs(
                    language_mass - language_target
                ):
                    break
                positions.append(language.popleft())
                language_mass += next_mass
            positions.append(i)
            nonlanguage_mass = after_aux_mass
            aux_seen += 1
        modes = remaining

    used = set(positions)
    if len(used) != len(positions) or aux_seen != aux_count:
        raise AssertionError("native auxiliary ordering lost or repeated a canonical position")
    positions.extend(i for i in range(len(windows)) if i not in used)
    if len(positions) != len(windows) or len(set(positions)) != len(windows):
        raise AssertionError("native auxiliary ordering must be a complete permutation")
    return tuple(windows[i] for i in positions)


def native_prefix_dataset_identity(
    base: str, *, replay_ratio: int, language_fraction: float,
    expected_order_sha: str | None, seed: int, no_shuffle: bool,
) -> str:
    """Bind all explicit schedule options, independently of language mixing."""
    payload = (
        base, "native-aux-prefix-v1", replay_ratio, language_fraction.hex(),
        expected_order_sha, seed, no_shuffle,
    )
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def native_prefix_resume_state(order_sha: str, windows_seen: int) -> dict[str, str | int]:
    """Store the canonical-order digest with the actual DCP partial cursor."""
    return {
        "native_aux_prefix_order_sha256": order_sha,
        "native_aux_prefix_windows_seen": windows_seen,
    }


def validate_native_prefix_resume(
    order_sha: str, windows_seen: int, epoch_progress: Mapping[str, object] | None,
) -> None:
    """Never apply a partial cursor without the exact order from the checkpoint."""
    if windows_seen:
        expected = native_prefix_resume_state(order_sha, windows_seen)
        if epoch_progress is None or any(epoch_progress.get(k) != v for k, v in expected.items()):
            raise ValueError(
                "native auxiliary prefix checkpoint order or local-window offset differs"
            )
