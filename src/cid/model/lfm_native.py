from __future__ import annotations

import math
import re
from typing import Any

import torch
from torch import Tensor

from .native_repetition import compact_loops, pending_collision, repeat_cost, safe_alternative


class LFMNativeDisplayDecoder:
    """Native confidence reveal with a private CID EOS boundary.

    Nearby competing proposals can be deferred for a fresh forward.
    Each pass commits at least one eligible position and at most the budget.

    The physical last Display cell is a CID-only sentinel, excluded from the
    native model forward. All other cells match LiquidAI's masked-LM canvas.
    Native answer markup stays internal; the external CID Display uses EOS.
    """

    def __init__(
        self, tokenizer: Any, *, mask_id: int, eos_id: int, loop_repair_enabled: bool = True
    ) -> None:
        self.tokenizer = tokenizer
        self.loop_repair_enabled = loop_repair_enabled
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
        if self.mask_id in ids or len(ids) < 4 or not hasattr(self.tokenizer, "decode"):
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
        for b, row in enumerate(display.tolist()):
            stop = row.index(self.eos_id)
            visible = row[:stop]
            positions = [p for p, t in enumerate(visible) if t == self.mask_id]
            if positions:
                candidates = logits[b, positions, :self.vocab_size].float().clone()
                if self.special_ids:
                    candidates[:, self.special_ids] = -torch.inf
                updates = self._select(
                    visible, positions, candidates, max_reveals_per_step,
                    repetition_score_multiplier if repair else 1.0,
                )
                for pos, token in updates:
                    if token == self.eos_id:
                        result[b, pos:-1] = self.mask_id
                    result[b, pos] = token
            self._stop_at_native_marker(result[b])
            if repair:
                self._repair_completed(result[b])
        return result

    def _select(
        self, visible: list[int], positions: list[int], scores: Tensor, budget: int,
        multiplier: float,
    ) -> list[tuple[int, int]]:
        """Greedy joint reveal. Defer unresolved collisions for a fresh forward."""
        confidence, guesses = scores.softmax(-1).max(-1)
        # Rank by the unmodified model distribution. A frequency penalty
        # before softmax can promote a repeat by downweighting its rivals.
        confidence[1:].masked_fill_(guesses[1:].eq(self.eos_id), -1.0)
        order = confidence.argsort(descending=True)
        ranked = torch.stack((order, guesses[order]), dim=1).tolist()
        chosen = []
        deferred = None
        # A native terminator often appears before the answer. Keep it
        # out of prose checks without committing EOS across any holes.
        if multiplier < 1.0:
            for i, token in enumerate(visible):
                if (
                    token == self.stop_ids[0]
                    and tuple(visible[i:i + len(self.stop_ids)]) == self.stop_ids
                ):
                    visible[i:] = [self.mask_id] * (len(visible) - i)
                    break
        for slot, token in ranked:
            pos = positions[slot]
            if token == self.eos_id:
                if slot == 0:
                    chosen.append((pos, token))
                    return chosen
                break
            if multiplier < 1.0:
                # Include tentative writes from this pass in every check.
                gap = pending_collision(visible, pos, token, self.mask_id, self.tokenizer)
                cost = repeat_cost(visible, pos, token, self.tokenizer, self.mask_id)
                if cost and not gap:
                    scores[slot, token] += cost * math.log(multiplier)
                    # A logit penalty must never induce an early stop.
                    scores[slot, self.eos_id] = -torch.inf
                    other = int(scores[slot].argmax())
                    if other != token and safe_alternative(
                        visible, pos, other, self.tokenizer, self.mask_id
                    ):
                        token = other
                        cost = 0
                # Do not let a punctuation-only canvas reinforce itself.
                # Keep a single sentence terminator eligible out of order.
                if callable(getattr(self.tokenizer, "decode", None)):
                    piece = self.tokenizer.decode([token]).strip()
                    if piece and not piece.strip(".,:!?，。！？："):
                        content = self.tokenizer.decode([t for t in visible if t != self.mask_id])
                        if not content.strip(" .,:!?，。！？：\n\t"):
                            gap = bool(content.strip()) or piece not in ".!?。！？"
                if gap or cost:
                    if deferred is None:
                        deferred = (pos, token)
                    continue
            visible[pos] = token
            chosen.append((pos, token))
            if len(chosen) == budget:
                return chosen
        # A new forward can resolve an ambiguous pair without inventing a
        # word. If nothing else can move, make progress on one position.
        if not chosen and deferred is not None:
            chosen.append(deferred)
        return chosen
