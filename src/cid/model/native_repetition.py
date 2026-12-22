"""Local repetition control for out-of-order native Display reveals."""

from __future__ import annotations

import re
from typing import Any

# Only collapse natural-language runs. Structured and numeric literals can
# intentionally contain arbitrary repetitions, including repeated lines.
_STRUCTURED = re.compile(
    r"[{}\[\]()<>=|_\x60\\/;]|\n[ \t]+|^\s*[-*#]|^\w+(?:,\w+){2,}", re.MULTILINE
)
_WORD = re.compile(r"[\u3400-\u9fff]|[^\W\u3400-\u9fff]+(?:['’][^\W\u3400-\u9fff]+)*")
_TRAILING_TAG = re.compile(r"\s*\[/\w+\]\s*$")


def repeat_cost(ids: list[int], pos: int, token: int, tokenizer: Any) -> int:
    """Extra log-penalty units for a proposed reveal in a contiguous island."""
    if token not in ids[max(0, pos - 1):pos + 2] and pos > 1:
        return 0
    piece = tokenizer.decode([token])
    # Only penalize word starts. Suppressing subwords in a repeated
    # phrase can turn it into a run of malformed or concatenated words.
    word = piece.strip()
    if not word.isalpha() or len(word) < 3:
        return 0
    # The first word often has a different token ID (no initial space).
    if pos <= 1 and len(ids) > 1:
        other = tokenizer.decode([ids[1 - pos]])
        if word == other.strip() and (piece if pos else other).startswith(" "):
            return 10
    if piece.startswith(" ") and token in ids[max(0, pos - 1):pos + 2]:
        return 10
    return 0


def safe_alternative(ids: list[int], pos: int, token: int, tokenizer: Any) -> bool:
    """Don't invent a name, join two words, or repeat the other neighbor."""
    piece = tokenizer.decode([token])
    if not piece or (pos and piece[0].isalnum()) or piece.strip()[:1].isupper():
        return False
    return not repeat_cost(ids, pos, token, tokenizer)


def compact_loops(text: str) -> str:
    """Keep one copy of a sustained loop and preserve unrelated suffixes."""
    if _STRUCTURED.search(_TRAILING_TAG.sub("", text)):
        return text
    words = list(_WORD.finditer(text))
    if len(words) < 4:
        return text
    # Compare words and intervening punctuation. Whitespace may vary across
    # cycles and the last word may end the answer instead of starting a copy.
    units = [
        (a.group().casefold(), text[a.end():b.start()].strip())
        for a, b in zip(words, words[1:], strict=False)
    ]
    units.append((words[-1].group().casefold(), text[words[-1].end():].strip()))
    chunks = []
    start = i = 0
    while i < len(words):
        for period in range(1, min(24, (len(words) - i) // 3) + 1):
            copies = 4 if period <= 2 else 3
            end = i + copies * period
            if end > len(words) or units[i] != units[i + period]:
                continue
            if any(c.isdigit() for word, _ in units[i:i + period] for c in word) and (
                period != 1 or not words[i].group().isnumeric() or units[i][1] != "."
                or words[i + 1].start() <= words[i].end() + 1
            ):
                continue
            j = i + period
            while j < len(words) and units[j][0] == units[j - period][0]:
                j += 1
                if j == len(words) or units[j - 1] != units[j - 1 - period]:
                    break
            if j < end:
                continue
            # Keep the original spelling and the final separator. Within
            # a confirmed loop a copy can restart after a partial cycle.
            end = j - (j - i) % period
            if j > end and units[j:j + period] == units[i:i + period]:
                end = j
                while units[end:end + period] == units[i:i + period]:
                    end += period
            chunks.append(text[start:words[i + period - 1].end()])
            start = words[end - 1].end()
            i = end
            break
        else:
            i += 1
    return "".join([*chunks, text[start:]])
