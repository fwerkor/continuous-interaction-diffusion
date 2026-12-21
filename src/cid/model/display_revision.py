"""Evidence-aware, editable confidence anchors for iterative Display decoding."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from cid.model.diffusion import CIDDiffusionScheduler


@dataclass(frozen=True, slots=True)
class DisplayRevisionConfig:
    """Runtime decoding parameters; anchors never turn Display into immutable text."""

    burst_probability: float = 0.95
    anchor_probability: float = 0.98
    correction_probability: float = 0.98
    correction_gain: float = 0.25
    correction_steps: int = 8
    max_burst_tokens: int = 16
    loop_repair_enabled: bool = False
    loop_min_tokens: int = 24
    loop_retries: int = 2

    def __post_init__(self) -> None:
        for field in ("burst_probability", "anchor_probability", "correction_probability"):
            if not 0.0 < getattr(self, field) <= 1.0:
                raise ValueError(f"{field} must be in (0, 1]")
        if not 0.0 <= self.correction_gain <= 1.0:
            raise ValueError("correction_gain must be in [0, 1]")
        if self.correction_steps < 1 or self.max_burst_tokens < 1:
            raise ValueError("correction_steps and max_burst_tokens must be positive")
        if self.loop_min_tokens < 1 or self.loop_retries < 0:
            raise ValueError("loop_min_tokens must be positive and loop_retries non-negative")


class DisplayRevisionController:
    """One controller per runtime trajectory; never share it between independent runs.

    Preserve confident proposals until a stronger alternative is consistently supported.
    A changed external evidence revision resets trust, not the Display content itself.
    """

    def __init__(
        self, config: DisplayRevisionConfig | None = None, *, tokenizer: Any | None = None
    ) -> None:
        self.config = config or DisplayRevisionConfig()
        self.tokenizer = tokenizer
        self.reset()

    def reset(self) -> None:
        self._trusted: Tensor | None = None
        self._candidate: Tensor | None = None
        self._streak: Tensor | None = None
        self._evidence: object = None
        self._last_step: int | None = None
        self._loop_attempts: dict[int, int] = {}
        self._loop_finalized: set[int] = set()
        self.loop_repairs = 0
        self.loop_fallbacks = 0
        self.loop_detected = 0

    def observe_native_step(self, step: int) -> None:
        """Only a trajectory restart invalidates native edit history.

        Percepts and result slots condition the model. Their arrival, disappearance
        or reallocation cannot reopen an accepted boundary or replace its prefix.
        """
        if self._last_step is not None and step <= self._last_step:
            self.reset()
        self._last_step = step

    def observe_context(self, context: object) -> None:
        """Update the revision epoch from the runtime's external evidence."""
        self.observe_evidence(
            step=int(context.step),
            facts_revision=context.facts.revision,
            sources=tuple(repr(item) for item in context.sources),
            percepts=tuple(repr(item) for item in context.percepts),
        )

    def observe_evidence(
        self,
        *,
        step: int,
        facts_revision: object,
        sources: tuple[object, ...] = (),
        percepts: tuple[object, ...] = (),
    ) -> None:
        """Invalidate non-native anchors when the external evidence changes."""
        evidence = (facts_revision, sources, percepts)
        if self._last_step is not None and (step <= self._last_step or evidence != self._evidence):
            self.reset()
        self._evidence = evidence
        self._last_step = step

    def refine_native_display(
        self,
        decoder: Any,
        token_ids: Tensor,
        logits: Tensor,
        *,
        revision_fraction: float,
        revision_margin: float,
        repetition_score_multiplier: float = 1.0,
        max_reveals_per_step: int = 2,
    ) -> Tensor:
        """Retain native confidence reveal while allowing gated edits to visible tokens.

        Revising a token reopens a MASK; the next forward pass fills it using
        the native model's confidence rule. A generated EOS must pass the
        same correction test as text. The final sentinel is never editable.
        """
        if not 0.0 <= revision_fraction <= 1.0 or revision_margin < 0.0:
            raise ValueError("invalid native Display revision parameters")
        if token_ids.ndim != 2 or logits.shape[:2] != token_ids.shape:
            raise ValueError("native Display/logits geometry differs")
        if not bool(token_ids[:, -1].eq(decoder.eos_id).all()):
            raise ValueError("native Display requires its terminal EOS")
        if (
            self._trusted is None
            or self._trusted.shape != token_ids.shape
            or self._trusted.device != token_ids.device
        ):
            self._trusted = torch.full_like(token_ids, -1)
            self._candidate = torch.full_like(token_ids, -1)
            self._streak = torch.zeros_like(token_ids)
        assert self._candidate is not None and self._streak is not None

        result = token_ids.clone()
        deferred_rows: set[int] = set()
        with torch.no_grad():
            for row_index in range(token_ids.shape[0]):
                row = token_ids[row_index]
                revised = result[row_index]
                if revision_fraction == 0.0:
                    continue
                # Score accepted tokens through the first real EOS. The last
                # position is a permanent sentinel, never a model prediction.
                boundaries = torch.nonzero(row[:-1] == decoder.eos_id).flatten()
                stop = int(boundaries[0]) if boundaries.numel() else row.numel() - 1
                end = min(stop + 1, row.numel() - 1)
                active = row[:end]
                scores = logits[row_index, :end, :decoder.vocab_size].float().clone()
                if decoder.special_ids:
                    scores[:, decoder.special_ids] = -torch.inf
                probabilities = scores.softmax(dim=-1)
                confidence, guesses = probabilities.max(dim=-1)
                current = probabilities.gather(-1, active[:, None]).squeeze(-1)
                gains = confidence - current
                margin = max(revision_margin, self.config.correction_gain)
                strong = (
                    active.ne(decoder.mask_id)
                    & guesses.ne(active)
                    & confidence.ge(self.config.correction_probability)
                    & gains.ge(margin)
                )
                candidate = self._candidate[row_index, :end]
                streak = self._streak[row_index, :end]
                same = candidate.eq(guesses) & self._trusted[row_index, :end].eq(active)
                streak.copy_(torch.where(strong, torch.where(same, streak + 1, 1), 0))
                candidate.copy_(torch.where(strong, guesses, -1))
                self._trusted[row_index, :end].copy_(active)
                ready = strong & streak.ge(self.config.correction_steps)
                positions = torch.nonzero(ready[:stop]).flatten()
                if positions.numel() and boundaries.numel() and stop >= 2 and bool(
                    active.ne(decoder.mask_id).all()
                ):
                    # A stable shifted suffix supports a local splice. Never
                    # count an unconfirmed substitution as an edit start.
                    proposal = logits[row_index, :-1, :decoder.vocab_size].argmax(dim=-1)
                    proposal[:end] = guesses
                    edit = CIDDiffusionScheduler(
                        decoder.mask_id, decoder.eos_id
                    )._structural_display_edit(
                        row[:-1], proposal, gains.masked_fill(~ready, -torch.inf),
                        eos_position=stop, revision_fraction=revision_fraction,
                        revision_margin=margin,
                    )
                    if edit is not None:
                        start, delete_count, inserted = edit
                        width = max(delete_count, len(inserted))
                        if start + width <= end and bool(ready[start : start + width].all()):
                            prefix = active.tolist()
                            updated = [*prefix[:start], *inserted, *prefix[start + delete_count:]]
                            revised[:-1] = decoder.mask_id
                            revised[:len(updated)] = row.new_tensor(updated)
                            self._trusted[row_index].fill_(-1)
                            self._candidate[row_index].fill_(-1)
                            self._streak[row_index].zero_()
                            deferred_rows.add(row_index)
                            continue
                if positions.numel():
                    visible = int(active[:stop].ne(decoder.mask_id).sum())
                    budget = max(1, math.ceil(visible * revision_fraction))
                    order = gains[positions].argsort(descending=True, stable=True)
                    revised[positions[order[:budget]]] = decoder.mask_id
                    deferred_rows.add(row_index)
                if boundaries.numel() and bool(ready[stop]):
                    revised[stop:-1] = decoder.mask_id
                    deferred_rows.add(row_index)
            filled = decoder.refine(
                result,
                logits,
                repetition_score_multiplier=repetition_score_multiplier,
                max_reveals_per_step=max_reveals_per_step,
            )
            for row_index in deferred_rows:
                # Do not immediately re-fill a token from logits computed for
                # the *old* Display; the next forward must observe the edit.
                filled[row_index] = result[row_index]
            for row_index in range(filled.shape[0]):
                changed = filled[row_index] != token_ids[row_index]
                self._trusted[row_index, changed] = -1
                self._candidate[row_index, changed] = -1
                self._streak[row_index, changed] = 0
        return filled

    def refine_display(
        self,
        scheduler: CIDDiffusionScheduler,
        token_ids: Tensor,
        logits: Tensor,
        *,
        reveal_fraction: float,
        revision_fraction: float,
        revision_margin: float,
        repetition_score_multiplier: float,
    ) -> Tensor:
        result = scheduler.refine_display(
            token_ids,
            logits,
            reveal_fraction=reveal_fraction,
            revision_fraction=revision_fraction,
            revision_margin=revision_margin,
            repetition_score_multiplier=repetition_score_multiplier,
        )
        if scheduler.eos_token_id is None:
            return result
        if (
            self._trusted is None
            or self._trusted.shape != token_ids.shape
            or (self._trusted.device != token_ids.device)
        ):
            self._trusted = torch.full_like(token_ids, -1)
            self._candidate = torch.full_like(token_ids, -1)
            self._streak = torch.zeros_like(token_ids)
        assert self._candidate is not None and self._streak is not None
        # Inference-only: no gradient graph and no mutation of caller inputs.
        with torch.no_grad():
            scores = logits.detach().float()
            proposed = scores.argmax(dim=-1)
            probabilities = torch.softmax(scores, dim=-1)
            proposed_prob = probabilities.gather(-1, proposed.unsqueeze(-1)).squeeze(-1)
            eos_id = scheduler.eos_token_id
            mask_id = scheduler.mask_token_id
            for row in range(token_ids.shape[0]):
                old_eos = torch.nonzero(token_ids[row] == eos_id, as_tuple=False).flatten()
                if not old_eos.numel():
                    continue
                eos = int(old_eos[0])
                trusted = self._trusted[row]
                candidate = self._candidate[row]
                streak = self._streak[row]

                # Only burst past the existing EOS when the entire contiguous run,
                # INCLUDING its new EOS, is confidently predicted. No guessed length.
                tail: list[int] = []
                confirmed_eos = False
                limit = min(token_ids.shape[1] - 1, eos + self.config.max_burst_tokens)
                for pos in range(eos, limit + 1):
                    if float(proposed_prob[row, pos]) < self.config.burst_probability:
                        break
                    next_token = int(proposed[row, pos])
                    if next_token == eos_id:
                        confirmed_eos = True
                        break
                    if next_token == mask_id:
                        break
                    tail.append(next_token)
                if tail and confirmed_eos:
                    end = eos + len(tail)
                    result[row, eos:end] = torch.tensor(
                        tail, device=result.device, dtype=result.dtype
                    )
                    result[row, end] = eos_id
                    result[row, end + 1 :] = mask_id

                # Previously accepted content, including EOS, is not changed by
                # a transient alternative, but may be replaced after repeated evidence.
                for pos in range(token_ids.shape[1]):
                    accepted = int(trusted[pos])
                    if accepted < 0:
                        continue
                    if accepted != int(token_ids[row, pos]):
                        trusted[pos] = -1
                        candidate[pos] = -1
                        streak[pos] = 0
                        continue
                    alternative = int(proposed[row, pos])
                    if alternative != accepted and (
                        float(proposed_prob[row, pos]) >= self.config.correction_probability
                        and float(proposed_prob[row, pos] - probabilities[row, pos, accepted])
                        >= self.config.correction_gain
                    ):
                        if alternative == int(candidate[pos]):
                            streak[pos] += 1
                        else:
                            candidate[pos] = alternative
                            streak[pos] = 1
                    else:
                        candidate[pos] = -1
                        streak[pos] = 0
                    if int(streak[pos]) >= self.config.correction_steps:
                        trusted[pos] = -1
                        candidate[pos] = -1
                        streak[pos] = 0
                    else:
                        result[row, pos] = accepted

                trusted_eos = torch.nonzero(trusted == eos_id, as_tuple=False).flatten()
                if trusted_eos.numel():
                    end = int(trusted_eos[0])
                    result[row, end] = eos_id
                    result[row, end + 1 :] = mask_id
                # Stale anchors beyond the current active span can never be reused.
                revised_eos = torch.nonzero(result[row] == eos_id, as_tuple=False).flatten()
                stop = int(revised_eos[0]) + 1 if revised_eos.numel() else token_ids.shape[1]
                trusted[stop:] = -1
                candidate[stop:] = -1
                streak[stop:] = 0
                # Trust only tokens that the model itself agrees with at high confidence.
                for pos in range(stop):
                    token = int(result[row, pos])
                    if token == mask_id or int(trusted[pos]) >= 0:
                        continue
                    if token == int(proposed[row, pos]) and (
                        float(proposed_prob[row, pos]) >= self.config.anchor_probability
                    ):
                        trusted[pos] = token
        if self.config.loop_repair_enabled:
            result = self._repair_repeated_suffix(result, scheduler)
        return result

    @staticmethod
    def _loop_start(tokens: list[int], mask_id: int) -> int | None:
        # A runaway loop must still be repeating at the end of the visible answer.
        # Two copies remain editable context; the extra copies are regenerated.
        for width in range(1, min(12, len(tokens) // 6) + 1):
            ending = tokens[-width:]
            if mask_id in ending:
                continue
            if tokens[-6 * width :] == ending * 6:
                start = len(tokens) - 6 * width
                while start >= width and tokens[start - width : start] == ending:
                    start -= width
                return start + 2 * width
        return None

    def _decoded_loop_start(self, tokens: list[int], mask_id: int) -> int | None:
        if self.tokenizer is None or mask_id in tokens:
            return None
        text = self.tokenizer.decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        match = re.search(r"(.{1,8})\1{5,}$", text, flags=re.DOTALL)
        if match is None:
            return None
        # Convert a character boundary back into token space conservatively.
        keep_characters = match.end() - 4 * len(match.group(1))
        for index in range(2, len(tokens)):
            prefix = self.tokenizer.decode(
                tokens[:index], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            if len(prefix) >= keep_characters:
                return index
        return None

    def _repair_repeated_suffix(self, result: Tensor, scheduler: CIDDiffusionScheduler) -> Tensor:
        assert self._trusted is not None
        assert self._candidate is not None
        assert self._streak is not None
        eos_id = scheduler.eos_token_id
        mask_id = scheduler.mask_token_id
        assert eos_id is not None
        with torch.no_grad():
            for row in range(result.shape[0]):
                if row in self._loop_finalized:
                    continue
                ids = result[row].tolist()
                stop = ids.index(eos_id) if eos_id in ids else len(ids)
                if stop < self.config.loop_min_tokens:
                    continue
                active = ids[:stop]
                start = self._loop_start(active, mask_id)
                if start is None:
                    start = self._decoded_loop_start(active, mask_id)
                if start is None or start < 2:
                    continue
                # Avoid cutting meaningful short results (IDs, true/false, codes)
                # and cap retries for the entire trajectory, not per changing prefix.
                self.loop_detected += 1
                attempts = self._loop_attempts.get(row, 0)
                if attempts < self.config.loop_retries:
                    self._loop_attempts[row] = attempts + 1
                    result[row, start:stop] = mask_id
                    self.loop_repairs += 1
                else:
                    result[row, start] = eos_id
                    result[row, start + 1 :] = mask_id
                    self.loop_fallbacks += 1
                    self._loop_finalized.add(row)
                self._trusted[row, start:] = -1
                self._candidate[row, start:] = -1
                self._streak[row, start:] = 0
        return result
