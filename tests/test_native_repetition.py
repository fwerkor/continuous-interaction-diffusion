from importlib import import_module

import pytest

torch = pytest.importorskip("torch")
native = import_module("cid.model.lfm_native")
repetition = import_module("cid.model.native_repetition")


class Tokenizer:
    all_special_ids = [0, 1]
    pieces = ["", "", " cat", " dog", " green", ".", " 0", "!", " end", "[/Answer]", " [/x] [/"]

    def __len__(self):
        return len(self.pieces)

    def decode(self, ids):
        return "".join(self.pieces[i] for i in ids)

    def encode(self, text, *, add_special_tokens=False):
        ids = []
        while text:
            token = next(
                i for i in reversed(range(2, len(self))) if text.startswith(self.pieces[i])
            )
            ids.append(token)
            text = text[len(self.pieces[token]):]
        return ids


def decode(rows, *, enabled=True, multiplier=0.7):
    decoder = native.LFMNativeDisplayDecoder(
        Tokenizer(), mask_id=0, eos_id=1, loop_repair_enabled=enabled
    )
    display = torch.tensor(rows)
    logits = torch.zeros((*display.shape, len(Tokenizer())))
    logits[:, :, 2] = 6
    logits[:, :, 3] = 5
    logits[:, 0, 2] = 12
    return decoder.refine(display, logits, repetition_score_multiplier=multiplier).tolist()


def test_rerank_uses_same_pass_and_both_sides_without_crossing_masks_or_eos():
    assert decode([[0, 0, 1], [4, 0, 1]]) == [[2, 3, 1], [4, 2, 1]]
    assert decode([[4, 0, 2, 1, 1], [4, 0, 1, 2, 1]]) == [[4, 3, 2, 1, 1], [4, 2, 1, 2, 1]]
    assert decode([[0, 0, 1]], multiplier=1) == [[2, 2, 1]]
    assert decode([[0, 0, 1]], enabled=False) == [[2, 2, 1]]
    cost = repetition.repeat_cost
    assert cost([4, 2, 0, 4], 2, 2, Tokenizer()) == 10
    assert cost([4, 2, 0, 0, 4, 2], 3, 2, Tokenizer()) == 0
    assert cost([6, 0, 6], 1, 6, Tokenizer()) == 0


def test_loop_compaction_preserves_suffix_and_private_sentinel():
    loop = [4, 2, 5] * 4 + [8, 1]
    expected = [4, 2, 5, 8, 1] + [0] * 8 + [1]
    assert decode([loop]) == [expected]
    assert decode([expected]) == [expected]
    assert decode([loop], enabled=False) == [loop]
    assert decode([loop], multiplier=1.0) == [loop]
    incomplete = [*loop[:-1], 0, 0, 0, 1]
    assert decode([incomplete])[0][:12] == loop[:12]


@pytest.mark.parametrize("text", [
    "very very good", "had had", "one two three one two three",
    "00000000000000000000", "3.141592653589793", "0 0 0 0 0 0", "1.1.1.1.1.1",
    "[0, 0, 0, 0, 0, 0]", "print('hi')\n" * 6, "a,b,c\n" * 6,
    "----\n" * 8, "def f():\n    pass\n" + "    pass\n" * 8,
])
def test_legitimate_repetition(text):
    assert repetition.compact_loops(text) == text


def test_repeated_sentences_and_internal_loops():
    compact = repetition.compact_loops
    assert compact("8. 8. 8. 8.\n8. 8.") == "8."
    assert compact("Start. " + "Go to sleep. " * 5 + "Done.") == "Start. Go to sleep. Done."

def test_protect_identifiers_and_handle_cjk_or_trailing_tags():
    compact = repetition.compact_loops
    assert compact("北京很好。" * 5 + "然后呢？") == "北京很好。然后呢？"
    assert compact("Wave after wave. " * 5 + "[/end]") == "Wave after wave. [/end]"
    assert compact("Run 123. " * 6) == "Run 123. " * 6
    assert compact("A B C A B C A B C A B A B C A B C") == "A B C"

def test_dangling_tag_cannot_hide_a_loop_or_truncate_normal_content():
    assert decode([[4, 2, 5] * 4 + [10, 1]])[0][:4] == [4, 2, 5, 1]
    normal = [4, 2, 5, 10, 1]
    assert decode([normal]) == [normal]
