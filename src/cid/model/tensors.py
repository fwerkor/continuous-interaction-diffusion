from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from cid.grounding import ObjectRef
from cid.lifecycle import MODELED_LIFECYCLES
from cid.state import CellLifecycle


class DeviceSemantic(Sequence[float]):
    """A semantic vector that stays on its source device until scalar access is required."""

    __slots__ = ("_tensor", "_sketch")

    def __init__(
        self,
        tensor: Tensor,
        *,
        sketch: tuple[float, ...] | None = None,
    ) -> None:
        if tensor.ndim != 1:
            raise ValueError("semantic tensor must be one-dimensional")
        self._tensor = tensor.detach()
        self._sketch = sketch

    @property
    def tensor(self) -> Tensor:
        return self._tensor

    def __len__(self) -> int:
        return self._tensor.numel()

    def __getitem__(self, index: int | slice) -> float | tuple[float, ...]:
        value = self._tensor[index]
        if isinstance(index, slice):
            return tuple(float(item) for item in value.detach().float().cpu().tolist())
        return float(value)

    def __iter__(self) -> Iterator[float]:
        return iter(self._tensor.detach().float().cpu().tolist())

    def __eq__(self, other: object) -> bool:
        if isinstance(other, DeviceSemantic):
            if self._tensor.shape != other._tensor.shape:
                return False
            return bool(torch.equal(self._tensor, other._tensor))
        if isinstance(other, Sequence):
            return tuple(self) == tuple(other)
        return NotImplemented

    def sketch(self, samples: int = 12) -> tuple[float, ...]:
        if self._sketch is not None and samples == len(self._sketch):
            return self._sketch
        if len(self) <= samples:
            return tuple(round(value, 3) for value in self)
        last = len(self) - 1
        indexes = torch.tensor(
            [round(index * last / (samples - 1)) for index in range(samples)],
            device=self._tensor.device,
        )
        values = self._tensor.index_select(0, indexes).detach().float().cpu().tolist()
        return tuple(round(float(value), 3) for value in values)


class DeviceSemanticBatch:
    """Shared device-resident semantic tensor for a partially occupied TCT."""

    __slots__ = ("_tensor",)

    def __init__(self, tensor: Tensor) -> None:
        if tensor.ndim != 2:
            raise ValueError("semantic batch tensor must have shape [slots, hidden]")
        self._tensor = tensor.detach()

    @property
    def tensor(self) -> Tensor:
        return self._tensor

    def row(
        self,
        slot: int,
        *,
        sketch: tuple[float, ...] | None = None,
    ) -> SharedDeviceSemantic:
        if not 0 <= slot < self._tensor.shape[0]:
            raise IndexError("semantic slot is outside batch capacity")
        return SharedDeviceSemantic(self, slot, sketch=sketch)


class SharedDeviceSemantic(DeviceSemantic):
    """DeviceSemantic row that also remembers its shared batch owner."""

    __slots__ = ("_owner", "_slot")

    def __init__(
        self,
        owner: DeviceSemanticBatch,
        slot: int,
        *,
        sketch: tuple[float, ...] | None = None,
    ) -> None:
        self._owner = owner
        self._slot = slot
        self._tensor = owner.tensor[slot]
        self._sketch = sketch

    @property
    def owner(self) -> DeviceSemanticBatch:
        return self._owner

    @property
    def slot(self) -> int:
        return self._slot


def semantic_as_tensor(
    semantic: Sequence[float],
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> Tensor:
    if isinstance(semantic, DeviceSemantic):
        return semantic.tensor.to(
            device=device,
            dtype=dtype or semantic.tensor.dtype,
        )
    return torch.tensor(semantic, device=device, dtype=dtype)


def semantic_batch_as_tensor(
    cells: Sequence[object],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if cells:
        first = cells[0]
        first_semantic = first.semantic
        if (
            first.occupied
            and first.lifecycle is not CellLifecycle.RETIRED
            and not isinstance(first_semantic, SharedDeviceSemantic)
        ):
            rows = [
                semantic_as_tensor(cell.semantic, device=device, dtype=dtype)
                for cell in cells
            ]
            return torch.stack(rows, dim=0).unsqueeze(0)

    owner: DeviceSemanticBatch | None = None
    retired: list[tuple[int, Sequence[float]]] = []
    occupied: list[bool] = []

    for slot, cell in enumerate(cells):
        occupied.append(bool(cell.occupied))
        semantic = cell.semantic
        if cell.occupied and cell.lifecycle is not CellLifecycle.RETIRED:
            if (
                not isinstance(semantic, SharedDeviceSemantic)
                or semantic.slot != slot
            ):
                owner = None
                break
            if owner is None:
                owner = semantic.owner
            elif semantic.owner is not owner:
                owner = None
                break
        elif cell.lifecycle is CellLifecycle.RETIRED:
            retired.append((slot, semantic))

    if owner is None:
        rows = [
            semantic_as_tensor(cell.semantic, device=device, dtype=dtype)
            for cell in cells
        ]
        return torch.stack(rows, dim=0).unsqueeze(0)

    tensor = owner.tensor.to(device=device, dtype=dtype)
    if not all(occupied):
        occupancy = torch.tensor(occupied, device=device, dtype=torch.bool)
        tensor = torch.where(
            occupancy.unsqueeze(-1),
            tensor,
            torch.zeros((), device=device, dtype=dtype),
        )
    if retired:
        tensor = tensor.clone()
        indices = torch.tensor(
            [slot for slot, _ in retired],
            device=device,
            dtype=torch.long,
        )
        rows = torch.stack(
            [
                semantic_as_tensor(semantic, device=device, dtype=dtype)
                for _, semantic in retired
            ],
            dim=0,
        )
        tensor.index_copy_(0, indices, rows)
    return tensor.unsqueeze(0)


@dataclass(slots=True)
class CIDTensorBatch:
    thought_semantic: Tensor
    role_features: Tensor
    uncertainty: Tensor
    local_noise: Tensor
    slot_occupancy: Tensor
    prompt_ids: Tensor
    display_ids: Tensor
    display_noise: Tensor
    fact_memory: Tensor
    percept_memory: Tensor
    source_memory: Tensor
    lifecycle_features: Tensor | None = None
    percept_thought_mask: Tensor | None = None
    percept_display_mask: Tensor | None = None
    prompt_padding_mask: Tensor | None = None
    display_padding_mask: Tensor | None = None
    fact_padding_mask: Tensor | None = None
    percept_padding_mask: Tensor | None = None
    source_padding_mask: Tensor | None = None
    sample_mask: Tensor | None = None
    # Percept tokens placed inside the backbone sequence, between prompt and
    # display. Routing a percept only through the parallel cross-attention left the
    # value unusable; the backbone's own self-attention is what actually reads
    # numbers (the same value supplied via the prompt is reproduced perfectly).
    percept_sequence_ids: Tensor | None = None
    percept_sequence_mask: Tensor | None = None


@dataclass(slots=True)
class CIDTensorOutput:
    thought_semantic: Tensor
    convergence_logits: Tensor
    allocation_logits: Tensor
    role_logits: Tensor
    uncertainty: Tensor
    noise_delta: Tensor
    lifecycle_logits: Tensor
    display_logits: Tensor
    need_logits: Tensor
    source_logits: Tensor
    need_target_cell_logits: Tensor
    need_target_display_logits: Tensor
    argument_presence_logits: Tensor
    argument_query: Tensor
    anchor_query: Tensor
    anchor_presence_logits: Tensor
    anchor_kind_logits: Tensor
    link_presence_logits: Tensor
    link_relation_logits: Tensor
    link_target_kind_logits: Tensor
    link_target_query: Tensor
    revision_logits: Tensor
    refresh_logits: Tensor
    auxiliary_loss: Tensor | None = None


def live_slot_occupancy(
    slot_occupancy: Tensor, lifecycle_features: Tensor | None
) -> Tensor:
    """Return neural occupancy while keeping RETIRED slots physically reserved."""

    occupancy = slot_occupancy.clamp(0.0, 1.0)
    if lifecycle_features is None:
        return occupancy
    retired_index = MODELED_LIFECYCLES.index(CellLifecycle.RETIRED)
    retired = lifecycle_features[..., retired_index : retired_index + 1].clamp(0.0, 1.0)
    return occupancy * (1.0 - retired)


def build_percept_routing_masks(
    target_cells: tuple[tuple[ObjectRef, ...], ...],
    target_display: tuple[tuple[ObjectRef, ...], ...],
    *,
    cell_slots: Mapping[str, int],
    thought_slots: int,
    display_length: int,
    device: torch.device,
    token_spans: tuple[tuple[tuple[int, int], ...], ...] | None = None,
    tokens_per_percept: int = 1,
) -> tuple[Tensor, Tensor]:
    """Routing masks from each percept to the Thought cells and Display rows it feeds.

    ``token_spans`` optionally gives, per percept, the Display rows that each of its
    token slots should reach. Without it a percept can only reach the whole Display,
    which never teaches the model that a specific digit belongs at a specific
    position -- the reason a verbatim value could not be reproduced.
    """
    if len(target_cells) != len(target_display):
        raise ValueError("percept target cell/display lists must have the same length")

    percept_count = len(target_cells)
    thought_mask = torch.zeros(
        (1, thought_slots, percept_count),
        dtype=torch.bool,
    )
    display_mask = torch.zeros(
        (1, display_length, percept_count),
        dtype=torch.bool,
    )

    thought_rows: list[int] = []
    thought_columns: list[int] = []
    display_rows: list[int] = []
    display_columns: list[int] = []

    for index, (cell_targets, display_targets) in enumerate(
        zip(target_cells, target_display, strict=True)
    ):
        if cell_targets:
            for target in cell_targets:
                slot = cell_slots.get(target.identifier)
                if slot is not None:
                    thought_rows.append(slot)
                    thought_columns.append(index)
        else:
            thought_rows.extend(range(thought_slots))
            thought_columns.extend([index] * thought_slots)

        if display_targets:
            for target in display_targets:
                if target.span is None:
                    continue
                start, end = target.span
                start = max(0, min(start, display_length))
                end = max(start, min(end, display_length))
                display_rows.extend(range(start, end))
                display_columns.extend([index] * (end - start))
        else:
            display_rows.extend(range(display_length))
            display_columns.extend([index] * display_length)
    if thought_rows:
        thought_mask[0, thought_rows, thought_columns] = True
    if display_rows:
        display_mask[0, display_rows, display_columns] = True

    if token_spans is not None:
        # Replace the blanket fallback with an explicit token->position routing so
        # supervision can align a percept value with the Display row that must
        # reproduce it.
        display_mask = _expand_token_spans(
            token_spans,
            percept_count=percept_count,
            display_length=display_length,
            tokens_per_percept=tokens_per_percept,
        )
        thought_mask = thought_mask.repeat_interleave(tokens_per_percept, dim=-1)
        if device.type != "cpu":
            display_mask = display_mask.to(device=device, non_blocking=True)
            thought_mask = thought_mask.to(device=device, non_blocking=True)
        return thought_mask, display_mask

    if tokens_per_percept > 1:
        thought_mask = thought_mask.repeat_interleave(tokens_per_percept, dim=-1)
        display_mask = display_mask.repeat_interleave(tokens_per_percept, dim=-1)

    if device.type == "cpu":
        return thought_mask, display_mask
    return (
        thought_mask.to(device=device, non_blocking=True),
        display_mask.to(device=device, non_blocking=True),
    )


def _expand_token_spans(
    token_spans: tuple[tuple[tuple[int, int], ...], ...],
    *,
    percept_count: int,
    display_length: int,
    tokens_per_percept: int,
) -> Tensor:
    """Build ``[1, display_length, percept_count * tokens_per_percept]`` from spans.

    A value such as ``8659`` tokenises into ``865`` + ``9``. Restricting each Display
    row to the single token that shares its offset left the model able to see only
    the final digit, which it then repeated. Every row covered by a numeric run may
    therefore attend to the whole run, so the model can reconstruct the full value.
    """

    width = percept_count * tokens_per_percept
    mask = torch.zeros((1, display_length, width), dtype=torch.bool)
    for index, spans in enumerate(token_spans):
        if not spans:
            mask[0, :, index * tokens_per_percept:(index + 1) * tokens_per_percept] = True
            continue
        base = index * tokens_per_percept
        # Group consecutive non-empty spans into runs; a run is one numeric value.
        run: list[tuple[int, int, int]] = []
        for slot, (start, end) in enumerate(spans):
            start = max(0, min(start, display_length))
            end = max(start, min(end, display_length))
            empty = end <= start
            if empty:
                if run:
                    _fill_run(mask, run, base, display_length, tokens_per_percept)
                    run = []
                continue
            run.append((slot, start, end))
        if run:
            _fill_run(mask, run, base, display_length, tokens_per_percept)
    return mask


def _fill_run(
    mask: Tensor,
    run: list[tuple[int, int, int]],
    base: int,
    display_length: int,
    tokens_per_percept: int,
) -> None:
    """Let every row of a numeric run attend to all of that run's percept tokens."""

    columns = [base + min(slot, tokens_per_percept - 1) for slot, _, _ in run]
    rows: set[int] = set()
    for _, start, end in run:
        rows.update(range(max(0, start), min(end, display_length)))
    for row in rows:
        for column in columns:
            mask[0, row, column] = True

