"""Reference-free degeneracy diagnostics for CID benchmark JSONL (not an answer grader)."""

from __future__ import annotations

import re
import statistics
from itertools import groupby


def _grams(sequence):
    return [tuple(sequence[i:i + 4]) for i in range(len(sequence) - 3)]


def _repetition(grams):
    return len(grams) - len(set(grams)), len(grams)


def measure(row, *, mask_id=None, eos_id=None):
    """Use original token IDs, respecting unresolved cells; never retokenize final text."""
    if mask_id is not None and mask_id == eos_id:
        raise ValueError("MASK and EOS must have distinct token IDs")
    s = row["final_text"]
    evaluation = row.get("evaluation", {})
    ids = row.get("final_display_ids")
    holes = evaluation.get("unresolved_display_tokens")
    token = longest = count = None
    if ids is not None and (mask_id is not None or holes == 0):
        if eos_id is not None and eos_id in ids:
            ids = ids[:ids.index(eos_id)]
        if mask_id is not None and holes is not None and ids.count(mask_id) != holes:
            raise ValueError("provided special IDs disagree with recorded unresolved token count")
        runs = [list(group) for is_mask, group in groupby(ids, lambda i: i == mask_id)
                if not is_mask]
        count = sum(map(len, runs))
        longest = max((sum(1 for _ in group) for run in runs for _, group in groupby(run)),
                      default=0)
        token = _repetition([gram for run in runs for gram in _grams(run)])
    words = re.findall(r"\w+", s.casefold())
    return {
        "chars": len(s), "tokens": count, "unresolved": holes, "longest_token_run": longest,
        "empty": not s.strip(), "symbol_only": bool(s.strip()) and not any(c.isalnum() for c in s),
        "whitespace_chars": sum(c.isspace() for c in s),
        "grams": {"token4": token, "word4": _repetition(_grams(words)),
                  "char4_no_space": _repetition(_grams("".join(s.split())))},
        "strict_token_exact": row.get("strict_exact_display"),
        "display_exact": evaluation.get("exact_display"),
        "task_answer_exact": row.get("task_metrics", {}).get("answer_exact"),
        "converged": evaluation.get("converged"),
        "coverage": evaluation.get("observation_coverage"),
        "steps": row.get("runtime_steps"),
    }


def summarize(records, *, mask_id=None, eos_id=None):
    cases = {}
    for row in records:
        key = row["example_id"]
        if key in cases:
            raise ValueError(f"duplicate example_id: {key}")
        cases[key] = measure(row, mask_id=mask_id, eos_id=eos_id)
    if not cases:
        raise ValueError("no benchmark records")
    rows = list(cases.values())
    result = {"n": len(rows)}
    for field in ("empty", "symbol_only", "converged", "strict_token_exact",
                  "display_exact", "task_answer_exact"):
        valid = [r[field] for r in rows if r[field] is not None]
        result[field] = {"count": sum(valid), "rated": len(valid)}
    for field in ("chars", "tokens", "unresolved", "steps", "longest_token_run", "coverage"):
        valid = [r[field] for r in rows if r[field] is not None]
        result[field] = {"known": len(valid), "mean": statistics.mean(valid) if valid else None,
                         "median": statistics.median(valid) if valid else None}
    chars = sum(r["chars"] for r in rows)
    result["whitespace_share"] = sum(r["whitespace_chars"] for r in rows) / chars if chars else None
    result["grams"] = {}
    for field in rows[0]["grams"]:
        valid = [r["grams"][field] for r in rows if r["grams"][field] is not None]
        excess, total = sum(x[0] for x in valid), sum(x[1] for x in valid)
        result["grams"][field] = {"known": len(valid), "excess": excess, "total": total,
                                  "excess_ratio": excess / total if total else None}
    return {"aggregate": result, "cases": cases}


def paired_changes(base, new):
    a, b = base["cases"], new["cases"]
    if a.keys() != b.keys():
        raise ValueError("paired runs require identical example IDs")
    result = {}
    for key in a:
        changes = {}
        for field in a[key]:
            if a[key][field] != b[key][field]:
                changes[field] = [a[key][field], b[key][field]]
        if changes:
            result[key] = changes
    return result
