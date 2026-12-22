"""Regressions for nonmonotonic native Display generation."""

from importlib import import_module

import pytest

torch = pytest.importorskip("torch")
decoder = import_module("cid.model.lfm_native").LFMNativeDisplayDecoder
repetition = import_module("cid.model.native_repetition")


class Vocabulary:
    all_special_ids = [0, 1]
    pieces = [
        "", "", " accurate", " and", " helpful", " answers", " 42", "ing",
        "[", " very", " Alice", " to", " your", " questions", "[/Answer]", ",", ":", ".",
    ]

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def encode(self, text, *, add_special_tokens=False):
        if text == "[/Answer]":
            return [14]
        return [self.pieces.index(" " + w) for w in text.split()]


def reveal(row, proposals, *, budget=2, multiplier=0.7):
    tok = Vocabulary()
    model = decoder(tok, mask_id=0, eos_id=1)
    logits = torch.full((1, len(row), len(tok)), -100.0)
    for pos, candidates in proposals.items():
        for token, score in candidates.items():
            logits[0, pos, token] = score
    return model.refine(
        torch.tensor([row]), logits, max_reveals_per_step=budget,
        repetition_score_multiplier=multiplier,
    )[0].tolist()


def test_simultaneous_proposals_around_a_hole_wait_for_context():
    proposals = {0: {2: 11}, 1: {3: 5, 4: 4}, 2: {2: 9, 4: 6}}
    row = [0, 0, 0, 1]
    assert reveal(row, proposals, multiplier=1.0) == [2, 0, 2, 1]
    assert reveal(row, proposals) == [2, 3, 0, 1]
    assert reveal([2, 3, 0, 1], {2: {2: 7, 4: 6}}) == [2, 3, 4, 1]
    assert reveal([0, 3, 2, 1], {0: {2: 7, 4: 6}}) == [4, 3, 2, 1]


def test_frequency_alone_never_changes_reveal_order():
    # Two earlier occurrences of a rival used to inflate slot 3's confidence.
    row = [4, 4, 5, 0, 0, 1]
    result = reveal(row, {3: {2: 6, 4: 5}, 4: {11: 6.2, 2: 5}}, budget=1)
    assert result == [4, 4, 5, 0, 11, 1]


def test_defer_without_inventing_eos_or_subwords_and_still_make_progress():
    assert reveal([2, 0, 0, 1], {1: {2: 6, 1: 5}, 2: {1: 5}}) == [2, 2, 0, 1]
    assert reveal([2, 0, 0, 1], {1: {2: 6, 7: 5}, 2: {4: 5}}) == [2, 0, 4, 1]
    assert reveal([0, 0, 0, 1], {0: {1: 9}, 1: {2: 7}, 2: {5: 8}}, budget=3) == [1, 0, 0, 1]


def test_phrase_can_complete_in_either_copy_but_not_across_a_hole():
    ids = [5, 11, 12, 13, 3, 5, 11, 12, 13]
    for pos in (2, 7):
        row = ids.copy()
        token, row[pos] = row[pos], 0
        assert repetition.repeat_cost(row, pos, token, Vocabulary(), 0) > 0
        row[1] = 0
        assert repetition.repeat_cost(row, pos, token, Vocabulary(), 0) == 0


@pytest.mark.parametrize("token", [6, 9, 10])
def test_no_conflict_on_numbers_emphasis_or_names(token):
    row = [0, 0, 0, 1]
    assert reveal(row, {0: {token: 9}, 1: {3: 3, 5: 2}, 2: {token: 8}}) == [token, 0, token, 1]


def test_completed_prose_and_plain_list_keep_distinct_suffixes():
    compact = repetition.compact_loops
    assert compact("a point point in time") == "a point in time"
    assert compact("accurate and accurate responses and responses.") == "accurate responses."
    assert compact("request request request.") == "request."
    assert compact("*red\n" * 4 + "*blue\n*green") == "*red\n*blue\n*green"
    assert compact("*red\n*red\n*blue") == "*red\n*red\n*blue"


@pytest.mark.parametrize("text", [
    "They had had a very very long day.", "over and over again", "Bora Bora",
    "1 + 1 = 2", "0 0 0 0", "print('point point')", "- item 1\n" * 5,
    "*red\n" * 4 + "* [blue]", "the answers to your questions and answers to your questions",
])
def test_preserve_valid_text(text):
    assert repetition.compact_loops(text) == text


def test_punctuation_does_not_seed_empty_canvas_ahead_of_words():
    row = [0, 0, 0, 1]
    assert reveal(row, {0: {15: 12}, 1: {5: 9, 4: 6}, 2: {3: 8, 4: 6}}) == [0, 5, 3, 1]


def test_mixed_separators_and_complete_clause_repeats():
    compact = repetition.compact_loops
    assert compact("request. request.... request. Done.") == "request. Done."
    assert compact("I love dogs. I love dogs. And cats.") == "I love dogs. And cats."
    assert compact("I love dogs. I love cats.") == "I love dogs. I love cats."
    assert compact("Done........\n") == "Done...\n"
    assert compact("a,,,,b\nc,,,,d\n") == "a,,,,b\nc,,,,d\n"
    assert compact("faster and faster") == "faster and faster"
    assert compact("you you're") == "you you're"
    assert compact('"point point"') == '"point point"'


def test_early_answer_marker_does_not_disable_prose_checks_or_close_holes():
    assert reveal([2, 3, 0, 14, 1], {2: {2: 6, 4: 5}}) == [2, 3, 4, 1, 1]
    assert reveal(
        [0, 0, 0, 14, 1], {0: {15: 12}, 1: {5: 9, 4: 6}, 2: {3: 8, 4: 6}}
    ) == [0, 5, 3, 14, 1]


def test_spaced_punctuation_run_and_colon_delimited_cycle():
    compact = repetition.compact_loops
    assert compact("Start. .. .. . . . Done.") == "Start... Done."
    assert compact("sky: blue sky: blue sky: blue. Done.") == "sky: blue. Done."
    assert compact("Wait... Really?") == "Wait... Really?"
    assert compact("1. 2. 3. 4. 5.") == "1. 2. 3. 4. 5."
    # One period can establish the end. More must wait for actual words.
    assert reveal([0, 0, 0, 1], {0: {5: 4, 2: 3}, 1: {17: 8, 4: 6}, 2: {17: 11}}) == [
        5, 0, 17, 1,
    ]
