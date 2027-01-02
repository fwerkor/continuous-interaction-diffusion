import pytest

from cid.display_quality import measure, paired_changes, summarize


def row(key, text, ids, *, holes=0, exact=None):
    return {"example_id": key, "final_text": text, "final_display_ids": ids,
            "evaluation": {"unresolved_display_tokens": holes, "exact_display": exact}}


@pytest.mark.parametrize("mask,eos", [(16, 7), (156895, 156892)])
def test_never_join_ngrams_or_runs_across_holes_or_count_tail(mask, eos):
    r = row("a", "ab ab", [3, 4, 3, mask, 4, 3, 4, eos, 9, 9, 9], holes=1)
    x = measure(r, mask_id=mask, eos_id=eos)
    assert x["tokens"] == 6 and x["grams"]["token4"] == (0, 0)
    assert x["longest_token_run"] == 1
    assert measure(r)["grams"]["token4"] is None
    with pytest.raises(ValueError, match="special IDs"):
        measure(r, mask_id=1001, eos_id=eos)


def test_repetition_lives_within_case_and_empty_does_not_win():
    a = summarize([row("a", "ha ha ha ha ha", [2] * 5, exact=True),
                   row("b", "ha ha ha ha", [2] * 4, exact=None)])
    assert a["aggregate"]["grams"]["token4"] == {
        "known": 2, "excess": 1, "total": 3, "excess_ratio": 1 / 3}
    b = summarize([row("b", " ... ", [3, 4]), row("a", " \n ", [], exact=False)])
    assert b["aggregate"]["empty"] == {"count": 1, "rated": 2}
    assert b["aggregate"]["symbol_only"]["count"] == 1
    assert b["aggregate"]["grams"]["token4"]["excess_ratio"] is None
    assert b["aggregate"]["display_exact"] == {"count": 0, "rated": 1}
    change = paired_changes(a, b)
    assert change["a"]["display_exact"] == [True, False]
    assert change["a"]["empty"] == [False, True]
    assert not measure(row("number", "000000", [3] * 6))["symbol_only"]


def test_reject_equal_mask_and_eos_even_when_there_are_no_holes():
    with pytest.raises(ValueError, match="distinct token IDs"):
        measure(row("x", "ok", [2, 3]), mask_id=2, eos_id=2)


def test_paired_cohort_and_duplicate_guards():
    r = row("a", "x", [3])
    with pytest.raises(ValueError, match="duplicate"):
        summarize([r, r])
    with pytest.raises(ValueError, match="identical"):
        paired_changes(summarize([r]), summarize([dict(r, example_id="b")]))
