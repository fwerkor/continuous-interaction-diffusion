from __future__ import annotations

import math
import re
from typing import Any

import torch
from torch import Tensor

from .native_repetition import compact_loops, repeat_cost, safe_alternative


class LFMNativeDisplayDecoder:
    """Native confidence reveal with a private CID EOS boundary.

    ``max_reveals_per_step`` defaults to 2: measured on 31 prompts it halves the
    forward-pass count (1.15 -> 0.59 forwards per output token) with unchanged
    output length and zero repetition loops, while 4+ degrades conditional
    independence between simultaneously revealed positions.

    The physical last Display cell is a CID-only sentinel, excluded from the
    native model forward. All other cells match LiquidAI's masked-LM canvas.
    Native answer markup stays internal; the external CID Display uses EOS.
    """

    def __init__(
        self, tokenizer: Any, *, mask_id: int, eos_id: int, loop_repair_enabled: bool = True
    ) -> None:
        self.tokenizer = tokenizer
        self.loop_repair_enabled = loop_repair_enabled and callable(
            getattr(tokenizer, "decode", None)
        )
        self.mask_id = int(mask_id)
        self.eos_id = int(eos_id)
        self.vocab_size = len(tokenizer)
        self.special_ids = tuple(
            int(token) for token in tokenizer.all_special_ids
            if token != eos_id and 0 <= int(token) < self.vocab_size
        )
        self.stop_ids = tuple(
            int(t) for t in tokenizer.encode("[/Answer]", add_special_tokens=False)
        )
        if not self.stop_ids:
            raise ValueError("the native LFM tokenizer must encode its answer terminator")
        if self.mask_id == self.eos_id:
            raise ValueError("MASK and EOS must be distinct")
        if any(token >= self.vocab_size for token in self.stop_ids):
            raise ValueError("native answer terminator lies outside tokenizer vocabulary")

    def _stop_at_native_marker(self, row: Tensor) -> None:
        # The marker can materialize out of order during diffusion. Commit it
        # only after the entire visible prefix is resolved.
        tokens = row.tolist()
        for pos in range(len(tokens) - len(self.stop_ids)):
            if (
                tuple(tokens[pos:pos + len(self.stop_ids)]) == self.stop_ids
                and self.mask_id not in tokens[:pos]
            ):
                row[pos:-1] = self.mask_id
                row[pos] = self.eos_id
                break

    def _repair_completed(self, row: Tensor) -> None:
        ids = row.tolist()
        ids = ids[:ids.index(self.eos_id)]
        if self.mask_id in ids or len(ids) < 4:
            return
        text = self.tokenizer.decode(ids)
        # A saturated answer can end with a dangling closing tag. Its
        # first token varies with leading whitespace. Only discard this
        # fragment if we also found a loop in the preceding prose.
        content = text
        if len(ids) == row.numel() - 1:
            content = re.sub(r"(?:[ \t]*\[/\w+\])?[ \t]*\[/\w*$", "", text)
        repaired = compact_loops(content)
        if repaired == content:
            return
        updated = self.tokenizer.encode(repaired, add_special_tokens=False)
        if (
            not updated or len(updated) >= len(ids)
            or any(t in self.special_ids or t == self.eos_id for t in updated)
            or self.tokenizer.decode(updated) != repaired
        ):
            return
        row[:len(updated)] = row.new_tensor(updated)
        row[len(updated):-1] = self.mask_id
        row[len(updated)] = self.eos_id

    def refine(
        self,
        display: Tensor,
        logits: Tensor,
        *,
        repetition_score_multiplier: float = 1.0,
        max_reveals_per_step: int = 2,
    ) -> Tensor:
        if not 0.0 < repetition_score_multiplier <= 1.0:
            raise ValueError("repetition_score_multiplier must be in (0, 1]")
        if max_reveals_per_step < 1:
            raise ValueError("max_reveals_per_step must be positive")
        if display.ndim != 2 or logits.ndim != 3:
            raise ValueError("expected Display [B,L] and logits [B,L,V]")
        if display.shape != logits.shape[:2] or logits.shape[-1] < self.vocab_size:
            raise ValueError("native logits and Display shapes differ")
        if not bool(display[:, -1].eq(self.eos_id).all()):
            raise ValueError("native decoder requires a terminal CID EOS sentinel")
        repair = self.loop_repair_enabled and repetition_score_multiplier < 1.0
        result = display.clone()
        for b in range(display.shape[0]):
            row = result[b]
            boundary = torch.nonzero(row[:-1].eq(self.eos_id), as_tuple=False).flatten()
            active_stop = int(boundary[0]) if boundary.numel() else row.numel() - 1
            # A reopened token before an accepted EOS remains editable. Only
            # a fully resolved prefix is complete.
            positions = torch.nonzero(row[:active_stop].eq(self.mask_id), as_tuple=False).flatten()
            if not positions.numel():
                self._stop_at_native_marker(row)
                if repair:
                    self._repair_completed(row)
                continue
            # Match LiquidAI's reference: mask out beyond-tokenizer vocabulary,
            # allow EOS, suppress every other registered special token.
            candidates = logits[b, positions, :self.vocab_size].float().clone()
            if self.special_ids:
                candidates[:, self.special_ids] = -torch.inf
            if repetition_score_multiplier < 1.0:
                # Nonmonotonic reveal: only discourage overused token types,
                # regardless of the order in which their positions were filled.
                visible = row[:active_stop]
                visible = visible[(visible != self.mask_id) & (visible != self.eos_id)]
                if visible.numel():
                    counts = torch.bincount(visible, minlength=self.vocab_size)
                    repeated = (counts - 1).clamp_min(0).clamp_max(5)
                    candidates += repeated.to(candidates.dtype)[None] * torch.log(
                        candidates.new_tensor(repetition_score_multiplier)
                    )
            probs = candidates.softmax(dim=-1)
            confidences, guesses = probs.max(dim=-1)
            # Reveal up to ``max_reveals_per_step`` positions per model forward,
            # highest native confidence first. The reference decoder reveals
            # exactly one, which forces a forward pass per generated token. This
            # budget is a pure throughput knob: it never changes the forward
            # graph, so neutral-state parity with the frozen backbone is
            # unaffected (only the confidence ranking is consulted).
            # Only the first unresolved position can close a complete prefix.
            # Leave later EOS predictions masked until a new forward sees that prefix.
            confidences[1:].masked_fill_(guesses[1:].eq(self.eos_id), -1.0)
            budget = min(int(max_reveals_per_step), int(confidences.numel()))
            visible_ids = row[:active_stop].tolist() if repair else []
            for slot in torch.argsort(confidences, descending=True)[:budget].tolist():
                if confidences[slot] < 0:
                    break
                position = int(positions[slot])
                if int(row[position]) != self.mask_id:
                    continue
                # Do not fill past a boundary accepted earlier in this call, so
                # a batched reveal can never resurrect MASKs after a real EOS.
                boundary = torch.nonzero(row[:-1].eq(self.eos_id), as_tuple=False).flatten()
                if boundary.numel() and position > int(boundary[0]):
                    continue
                guess = int(guesses[slot])
                if repair and guess != self.eos_id:
                    # Check both neighbors, including earlier reveals from
                    # this forward. Don't force a third choice between repeats.
                    cost = repeat_cost(visible_ids, position, guess, self.tokenizer)
                    if cost:
                        candidates[slot, guess] += cost * math.log(repetition_score_multiplier)
                        if self.mask_id in visible_ids[:position]:
                            candidates[slot, self.eos_id] = -torch.inf
                        alternate = int(candidates[slot].argmax())
                        if alternate == self.eos_id or safe_alternative(
                            visible_ids, position, alternate, self.tokenizer
                        ):
                            guess = alternate
                    visible_ids[position] = guess
                if guess == self.eos_id:
                    row[position:-1] = self.mask_id
                    row[position] = self.eos_id
                    break
                row[position] = guess
                self._stop_at_native_marker(row)
            if repair:
                self._repair_completed(row)
        return result
