"""Optional native Display-only correction course, sourced from frozen training rollouts."""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import torch
from torch import Tensor

from cid.runtime.bindings import canonical_work_key


class NativeRevisionCourse:
    def __init__(self, path, *, expected_sha: str, training_sha: str,
                 init_checkpoint=None, resume=None, lineage_path=None, lineage_sha=None,
                 weight: float = 0.25):
        if not math.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("native revision course weight must be in (0, 1]")
        self.weight = weight
        raw = Path(path).read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        if self.sha256 != expected_sha:
            raise ValueError("native revision course SHA mismatch")
        data = json.loads(raw)
        if data.get("format") != "cid-native-revision-course-v1":
            raise ValueError("unsupported native revision course format")
        if data["training_subset_sha"] != training_sha:
            raise ValueError("native revision course is bound to a different training dataset")
        self.lineage_sha256 = None
        if lineage_path:
            self.lineage_sha256 = self._validate_lineage(
                data, lineage_path, lineage_sha, init_checkpoint, resume
            )
        elif not resume and (
            not init_checkpoint
            or Path(init_checkpoint).resolve() != Path(data["parent_dcp"]).resolve()
        ):
            raise ValueError("native revision course requires its selected Stage B parent")
        elif lineage_sha:
            raise ValueError("native revision course lineage SHA provided without manifest")
        self.selected_weight_sha = data["collection"]["release_weight_sha"]
        self.mask_id, self.eos_id = data["mask_id"], data["eos_id"]
        self.entries = {}
        self.counts = Counter()
        self.label_counts = Counter()
        for entry in data["entries"]:
            k = (entry["id"], entry["source_step"])
            if k in self.entries:
                raise ValueError("duplicate native revision course transition")
            if entry["supervision_step"] != entry["source_step"] + 1:
                raise ValueError("invalid native revision supervision step")
            if not entry["receipts"]:
                raise ValueError("native revision course requires verified receipts")
            if entry["mode"] not in {"full", "span", "partial", "visible", "stable-boundary"}:
                raise ValueError("unknown native revision course mode")
            self.entries[k] = entry

    @staticmethod
    def _file_sha(path):
        sha = hashlib.sha256()
        with Path(path).open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                sha.update(chunk)
        return sha.hexdigest()

    def _validate_lineage(self, data, path, expected_sha, init_checkpoint, resume):
        raw = Path(path).read_bytes()
        observed_sha = hashlib.sha256(raw).hexdigest()
        if observed_sha != expected_sha:
            raise ValueError("native revision lineage manifest SHA mismatch")
        m = json.loads(raw)
        if (m["format"] != "cid-native-revision-lineage-v1"
                or m["course_sha256"] != self.sha256
                or Path(m["selected_parent"]).resolve() != Path(data["parent_dcp"]).resolve()
                or m["selected_weight_sha256"] != data["collection"]["release_weight_sha"]):
            raise ValueError("native revision continuation is not from the selected parent")
        if not resume:
            if (not init_checkpoint
                    or Path(init_checkpoint).resolve() != Path(m["checkpoint"]).resolve()):
                raise ValueError("native revision continuation checkpoint does not match manifest")
            ck = Path(init_checkpoint)
            if m.get("mode") == "selected-parent":
                proof = Path(m["export_provenance_path"])
                if self._file_sha(proof) != m["export_provenance_sha256"]:
                    raise ValueError("native revision selected parent export proof changed")
                export = json.loads(proof.read_bytes())
                if (ck.resolve() != Path(data["parent_dcp"]).resolve()
                        or Path(export["checkpoint"]).resolve() != ck.resolve()
                        or export["weight_sha256"] != m["selected_weight_sha256"]
                        or export["all_finite"] is not True):
                    raise ValueError("native revision selected DCP differs from the frozen export")
            else:
                launch_path = Path(m["stage1_launch_path"])
                if self._file_sha(launch_path) != m["stage1_launch_sha256"]:
                    raise ValueError("native revision continuation launch record changed")
                launch = json.loads(launch_path.read_bytes())
                parent = launch_path.parent / launch["parent_dcp"]
                selected_hashes = [
                    launch[key] for key in ("parent_portable_sha", "parent_selected_weight_sha")
                    if key in launch
                ]
                if (parent.resolve() != Path(data["parent_dcp"]).resolve()
                        or not selected_hashes
                        or any(value != m["selected_weight_sha256"] for value in selected_hashes)):
                    raise ValueError("native revision launch did not select this parent")
                proof = Path(m["export_provenance_path"])
                if self._file_sha(proof) != m["export_provenance_sha256"]:
                    raise ValueError("native revision continuation export proof changed")
                export = json.loads(proof.read_bytes())
                if (Path(export["checkpoint"]).resolve() != ck.resolve()
                        or export["weight_sha256"] != m["checkpoint_weight_sha256"]
                        or export["all_finite"] is not True):
                    raise ValueError("native revision continuation differs from its cold export")
            paths = tuple(ck.rglob("*"))
            if ck.is_symlink() or any(x.is_symlink() for x in paths):
                raise ValueError("native revision continuation cannot contain symlinks")
            actual_files = {x.relative_to(ck).as_posix(): x for x in paths if x.is_file()}
            if not actual_files or set(actual_files) != set(m["files"]):
                raise ValueError("native revision continuation files differ from manifest")
            for name, digest in m["files"].items():
                # Membership is checked against canonical actual relative paths, including
                # distributed/*.distcp and .metadata, never arbitrary supplied paths.
                if self._file_sha(actual_files[name]) != digest:
                    raise ValueError("native revision continuation checkpoint SHA mismatch")
        return observed_sha

    def exposure_windows(self, examples):
        """One bounded auxiliary teacher exposure per verified transition."""
        from cid.model.training import CIDRolloutWindow

        by_id = {x.example_id: x for x in examples}
        result = []
        for key, step in sorted(self.entries):
            if key not in by_id:
                raise ValueError("native revision course references a missing training example")
            result.append(CIDRolloutWindow(
                example=by_id[key], source_steps=(step,), loss_weight=self.weight,
                native_revision_course=True,
            ))
        return tuple(result)

    def render(self, example, source_step, supervision_step, reference, canvas, *,
               mask_id, eos_id, vocab_size):
        entry = self.entries.get((example.example_id, source_step))
        if entry is None or supervision_step != entry["supervision_step"]:
            return None
        if (mask_id, eos_id) != (self.mask_id, self.eos_id) or mask_id == eos_id:
            raise ValueError("native revision course special token mismatch")
        expected_receipts = [
            (canonical_work_key(event.source, event.arguments), event.version, event.arrival_step)
            for event in sorted(example.events, key=lambda event: event.arrival_step)
        ]
        observed = [(r["work_key"], r["version"], r["scheduled_step"])
                    for r in entry["receipts"]]
        if (not expected_receipts or observed != expected_receipts
                or any(r["actual_runtime_step"] < r["scheduled_step"]
                       or r["scheduled_step"] > supervision_step for r in entry["receipts"])):
            raise ValueError("native revision course receipt lineage is inconsistent")
        if hashlib.sha256(example.target_display.encode()).hexdigest() != entry["target_text_sha"]:
            raise ValueError("native revision course reply lineage mismatch")
        if reference[0].tolist() != entry["reference_ids"]:
            raise ValueError("native revision course reference/tokenizer mismatch")
        rows = entry["raw_ids"]
        if (not rows or len(rows) > canvas.shape[1] or rows[-1] != eos_id
                or any(not isinstance(t, int) or not 0 <= t < vocab_size for t in rows)):
            raise ValueError("native revision course raw Display does not fit the canvas")
        return self.render_entry(entry, reference, canvas, mask_id=mask_id, eos_id=eos_id)

    def render_entry(self, entry, reference: Tensor, canvas: Tensor, *, mask_id, eos_id):
        gold = reference[0].tolist()
        if not 0 < len(gold) < canvas.shape[1] or mask_id in gold or eos_id in gold:
            raise ValueError("native revision course requires complete lexical reference")
        old = [mask_id if t == eos_id else t for t in entry["raw_ids"][:-1]]
        ids = torch.full_like(canvas, mask_id)
        labels = torch.full_like(canvas, -100)
        ids[:, :len(old)] = ids.new_tensor(old)
        ids[:, -1] = eos_id
        mode = entry["mode"]
        if mode == "full":
            ids[:, :-1].fill_(mask_id)
        elif mode in {"span", "partial"}:
            # Use aligned correction targets only in training. Trailing MASK
            # capacity is not a semantic deletion target.
            for tag, start, stop, _, _ in SequenceMatcher(
                None, old, gold, autojunk=False
            ).get_opcodes():
                if tag not in {"replace", "delete"}:
                    continue
                stride = 1 if mode == "span" else 2
                ids[:, start:stop:stride] = mask_id
        elif mode == "stable-boundary":
            start = entry["boundary_start"]
            visible = entry["raw_ids"][:entry["raw_ids"].index(eos_id)]
            # Native runtime folds the lexical delimiter into an early logical EOS.
            # The verified final exact reply is unchanged; only train its lexical end.
            if (entry.get("stable_verified") is not True
                    or entry.get("final_display_exact") is not True
                    or entry.get("phase") != "steady"
                    or not 0 <= start < len(gold)
                    or not start < len(visible) <= len(gold)
                    or visible != gold[:len(visible)]):
                raise ValueError("stable boundary contrast must preserve verified reply prefix")
            ids[:, start:len(gold)] = mask_id
        labels[:, :len(gold)] = torch.where(
            ids[:, :len(gold)].ne(reference), reference, -100
        )
        # An exact unchanged answer should retain ordinary supervision, never
        # consume a Display-only correction sample with all targets ignored.
        if not bool(labels.ne(-100).any()):
            return None
        self.counts[mode] += 1
        self.label_counts[mode] += int(labels.ne(-100).sum())
        return ids, labels, mode
