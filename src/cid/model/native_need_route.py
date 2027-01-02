"""Opt-in bounded teacher-state Need/Thought/control exposures from verified training index."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from cid.contracts import FreshnessDemand
from cid.data import DISPLAY_UNKNOWN_MARKER
from cid.runtime.bindings import canonical_work_key


class NativeNeedRouteIndex:
    def __init__(self, path, *, expected_sha, training_sha, revision_course, weight=0.25):
        if not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("native Need route weight must be in (0, 1]")
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        data = json.loads(raw)
        if (
            self.sha256 != expected_sha
            or data["format"] != "cid-native-need-route-index-v1"
            or data["source_train_sha256"] != training_sha
            or data["sidecar_sha256"] != revision_course.sha256
            or data["selected_parent_weight_sha256"] != revision_course.selected_weight_sha
        ):
            raise ValueError("native Need route index does not match verified training lineage")
        self.weight = weight
        self.revision_course = revision_course
        self.entries = {}
        self.counts = Counter()
        self.source_labels = Counter()
        for e in data["entries"]:
            key = (e["id"], e["source_step"])
            if (
                key in self.entries
                or e["supervision_step"] != e["source_step"] + 1
                or e["oracle_future_values_included"] is not False
                or e["mode"]
                not in {
                    "positive_pending_audit",
                    "negative_completed_once",
                    "negative_available_unnecessary_teacher",
                }
            ):
                raise ValueError("invalid native Need route index entry")
            self.entries[key] = e
        if dict(Counter(e["mode"] for e in self.entries.values())) != data["counts"]:
            raise ValueError("native Need route declared counts differ from entries")

    def exposure_windows(self, examples):
        from cid.model.training import CIDRolloutWindow

        by_id = {x.example_id: x for x in examples}
        if any(key not in by_id for key, _ in self.entries):
            raise ValueError("native Need route training example missing")
        return tuple(
            CIDRolloutWindow(
                example=by_id[key],
                source_steps=(step,),
                loss_weight=self.weight,
                native_need_route=True,
            )
            for key, step in sorted(self.entries)
        )

    @staticmethod
    def mask_display(targets):
        # Keep Display *input* and all causal control/Thought targets unchanged.
        # Remove these redundant Display losses for control-only auxiliary exposure.
        targets.display_ids.fill_(-100)
        targets.display_answer_ids = None
        targets.display_answer_position_mask = None

    @staticmethod
    def _verified_receipt_history(example, receipt, history, source_step):
        if not receipt:
            return False
        scheduled = receipt["scheduled_step"]
        actual = receipt.get("runtime_step", receipt.get("actual_runtime_step"))
        if actual is None or not scheduled <= actual <= source_step:
            return False
        matches = [
            b.need_id
            for b in example.binding_targets
            if canonical_work_key(b.source, b.arguments) == receipt["work_key"]
        ]
        event = [
            ev
            for ev in example.events
            if canonical_work_key(ev.source, ev.arguments) == receipt["work_key"]
            and ev.version == receipt["version"]
            and ev.arrival_step == scheduled
        ]
        return len(event) == 1 and len(matches) == 1 and history == {matches[0]: scheduled}

    def apply(
        self,
        example,
        source_step,
        supervision_step,
        target_display,
        targets,
        *,
        observed_binding_ids,
        binding_observation_steps,
    ):
        e = self.entries.get((example.example_id, source_step))
        if not e or e["supervision_step"] != supervision_step:
            raise ValueError("native Need route supervision step mismatch")
        target_sha = hashlib.sha256(
            json.dumps(
                target_display, sort_keys=True, separators=(",", ":"), ensure_ascii=False
            ).encode()
        ).hexdigest()
        if target_sha != e["target_display_sha256"]:
            raise ValueError("native Need route target lineage mismatch")
        positive = targets.need_targets.gt(0)
        n = int(positive.sum())
        source_labels = targets.source_targets[targets.source_targets.ne(-100)]
        history = dict(binding_observation_steps)
        if e["mode"] == "positive_pending_audit":
            pending = e["pending_need"]
            if not pending or not e["receipt"] or not e["target_has_unknown"]:
                raise ValueError("native Need route positive requires pending evidence")
            source = [raw["name"] for raw in example.source_descriptors].index(pending["source"])
            receipt = e["receipt"]
            pending_key = canonical_work_key(pending["source"], pending["arguments"])
            pending_targets = [
                b
                for b in example.binding_targets
                if b.need_id == pending["need_id"]
                and canonical_work_key(b.source, b.arguments) == pending_key
                and b.first_need_step == supervision_step
                and b.executable_step == supervision_step
                and b.owner_cell_id == pending["owner_cell_id"]
            ]
            pending_events = [
                ev.arrival_step
                for ev in example.events
                if canonical_work_key(ev.source, ev.arguments) == pending_key
            ]
            if (
                not self._verified_receipt_history(example, receipt, history, source_step)
                or len(pending_targets) != 1
                or not pending_events
                or min(pending_events) <= supervision_step
                or pending["need_id"] in observed_binding_ids
                or pending["first_need_step"] != supervision_step
                or pending["executable_step"] != supervision_step
                or e["target_completed"]
                or DISPLAY_UNKNOWN_MARKER not in target_display
                or bool(targets.convergence_targets.gt(0.5).any())
                or n != 1
                or source_labels.tolist() != [source]
                or targets.source_targets[positive].tolist() != [source]
            ):
                raise ValueError("native Need route positive differs from verified causal state")
        else:
            if n or source_labels.numel() or observed_binding_ids:
                raise ValueError("native Need route negative requests unexpected information")
            if e["pending_need"] is not None:
                raise ValueError("native Need route negative has a pending need")
            if (
                e["target_completed"] is not True
                or e["target_has_unknown"] is not False
                or DISPLAY_UNKNOWN_MARKER in target_display
                or target_display != example.target_display
            ):
                raise ValueError("native Need route negative requires a complete known answer")
            if e["mode"] == "negative_completed_once":
                stable = self.revision_course.entries.get((example.example_id, source_step))
                source_display = next(
                    (d.text for d in example.display_targets if d.step == source_step), None
                )
                if (
                    not self._verified_receipt_history(example, e["receipt"], history, source_step)
                    or len(example.binding_targets) != 1
                    or example.binding_targets[0].freshness is not FreshnessDemand.ONCE
                    or len(example.events) != 1
                    or source_display != target_display
                    or not stable
                    or stable["phase"] != "steady"
                    or stable.get("mode") != "stable-boundary"
                    or stable.get("final_display_exact") is not True
                    or stable.get("stable_verified") is not True
                    or stable.get("receipts") != [e["receipt"]]
                ):
                    raise ValueError("native Need route once negative must be verified stable")
                eos_id = self.revision_course.eos_id
                visible = stable["raw_ids"][: stable["raw_ids"].index(eos_id)]
                ref = stable["reference_ids"]
                if (
                    not stable["boundary_start"] < len(visible) <= len(ref)
                    or visible != ref[: len(visible)]
                    or stable["target_text_sha"]
                    != hashlib.sha256(target_display.encode()).hexdigest()
                ):
                    raise ValueError("native Need route once negative has no known closure")
            elif (
                history
                or e["receipt"] is not None
                or example.events
                or example.binding_targets
                or not example.source_descriptors
                or example.metadata.get("training_mode") != "tools_available_unnecessary"
            ):
                raise ValueError("native Need route unnecessary negative cannot have evidence work")

        self.mask_display(targets)
        self.counts[e["mode"]] += 1
        self.source_labels[e["mode"]] += int(source_labels.numel())
