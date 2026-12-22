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
_EMPHASIS = frozenset({
    "very", "had", "that", "more", "again", "over", "ever", "far", "time",
    "better", "less", "really", "much", "many", "long", "well", "bye", "never",
})
_BULLET = re.compile(r"[-*] *[a-zA-Z]+(?: +[a-zA-Z]+)*")
_DOUBLE = re.compile(r"\b([A-Za-z]{3,})(?: +(?:(?:and|or) +)?\1\b(?!['’\-]))+", re.IGNORECASE)
_TRAILING_TAG = re.compile(r"\s*\[/\w+\]\s*$")


def repeat_cost(
    ids: list[int], pos: int, token: int, tokenizer: Any, mask: int = -1
) -> int:
    """Local log-penalty units. Never infer a phrase across an unresolved cell."""
    left, right = ids[max(0, pos - 16):pos], ids[pos + 1:pos + 17]
    if token not in ids[max(0, pos - 64):pos + 65] and pos > 1:
        return 0
    if not callable(getattr(tokenizer, "decode", None)):
        # Token-only callers can still identify a completed triple.
        return int(left[-1:] == right[:1] == [token])
    piece = tokenizer.decode([token])
    word = piece.strip()
    if word in {",", ":", "，", "："} and (left[-1:] == [token] or right[:1] == [token]):
        context = tokenizer.decode([t for t in left + right if t != mask])
        return 10 if not _STRUCTURED.search(context) else 0
    if not word.isalpha() or len(word) < 3:
        return 0
    local = [t for t in left + [token] + right if t != mask]
    if _STRUCTURED.search(tokenizer.decode(local)):
        return 0
    if word.casefold() in _EMPHASIS or word[0].isupper():
        return 0
    # Initial words may have a distinct unspaced spelling.
    if pos <= 1 and len(ids) > 1 and ids[1 - pos] != mask:
        other = tokenizer.decode([ids[1 - pos]])
        if word == other.strip() and (piece if pos else other).startswith(" "):
            return 10
    if not piece.startswith(" "):
        return 0
    if left[-1:] == [token] or right[:1] == [token]:
        return 10
    for side in (left[::-1], right):
        if (
            len(side) >= 2 and side[1] == token and side[0] != mask
            and tokenizer.decode([side[0]]).strip().casefold() in {"and", "or", ","}
        ):
            return 6
    # Discourage completing a previously seen four-token phrase. Either
    # copy can be to the right. Never skip holes within a matching span.
    for start in range(max(0, pos - 3), min(pos + 1, len(ids) - 3)):
        phrase = ids[start: start + 4]
        phrase[pos - start] = token
        if mask in phrase:
            continue
        for j in range(max(0, start - 64), min(len(ids) - 3, start + 65)):
            if abs(j - start) >= 4 and ids[j] == phrase[0] and ids[j:j + 4] == phrase:
                return 7
    # Catch a periodic phrase completed from either direction or in the
    # middle. Require two full adjacent copies in one contiguous island.
    seq = left + [token] + right
    for width in range(2, min(12, len(seq) // 2) + 1):
        lo = max(0, len(left) - 2 * width + 1)
        hi = min(len(left), len(seq) - 2 * width)
        for start in range(lo, hi + 1):
            mid = start + width
            block = seq[start:mid]
            if mask not in block and block == seq[mid:mid + width]:
                return 8
    return 0


def pending_collision(ids: list[int], pos: int, token: int, mask: int, tokenizer: Any) -> bool:
    """A nearby duplicate with a missing separator needs a fresh forward."""
    if not callable(getattr(tokenizer, "decode", None)):
        return False
    for direction in (-1, 1):
        other = pos + 2 * direction
        if 0 <= other < len(ids) and ids[other] == token and ids[pos + direction] == mask:
            piece = tokenizer.decode([token])
            word = piece.strip()
            if (
                piece.startswith(" ") and word.isalpha() and word.islower()
                and len(word) >= 3 and word not in _EMPHASIS
            ):
                local = [t for t in ids[max(0, pos - 16):pos + 17] if t != mask]
                return not _STRUCTURED.search(tokenizer.decode(local))
    return False


def safe_alternative(ids: list[int], pos: int, token: int, tokenizer: Any, mask: int = -1) -> bool:
    """Avoid inventing names or numbers, splitting words, or moving a repeat."""
    if not callable(getattr(tokenizer, "decode", None)):
        return True
    piece = tokenizer.decode([token])
    if not piece or (pos and piece[0].isalnum()) or piece.strip()[:1].isupper():
        return False
    if not piece.strip().isalpha():
        return False
    return not repeat_cost(ids, pos, token, tokenizer, mask) and not pending_collision(
        ids, pos, token, mask, tokenizer
    )


def _collapse_word(match: re.Match[str]) -> str:
    word = match[1]
    if word.lower().endswith("er") and " and " in match[0]:
        return match[0]
    if word.lower() in _EMPHASIS or not match[0].split()[-1].islower():
        return match[0]
    return word


def _compact_bullets(text: str) -> str:
    # Restrict this exception to entire lists of plain prose labels. A
    # repeated row in markup, code, numbered data or a table is meaningful.
    lines = text.splitlines(keepends=True)
    if not all(_BULLET.fullmatch(line.rstrip()) for line in lines):
        return text
    result = []
    i = 0
    while i < len(lines):
        end = i + 1
        while end < len(lines) and lines[end].rstrip() == lines[i].rstrip():
            end += 1
        result.extend(lines[end - 1:end] if end - i >= 3 else lines[i:end])
        i = end
    return "".join(result)


def compact_loops(text: str) -> str:
    """Keep one copy of a sustained loop and preserve unrelated suffixes."""
    if text.startswith(("*", "-")):
        return _compact_bullets(text)
    if _STRUCTURED.search(_TRAILING_TAG.sub("", text)):
        return text
    if re.search(r'["“”]|^\w+,,', text, re.MULTILINE):
        return text
    if not re.search(r"\d", text):
        # Ignore variable punctuation inside a sustained stutter, but
        # preserve the final separator and the following sentence.
        text = re.sub(r"\b([a-zA-Z]{3,})(?:[.,:!?]+ +\1\b){2,}", r"\1", text)
        text = re.sub(r"\b([A-Za-z]{2,8}?)\1{3,}\b", r"\1", text)
        text = re.sub(r"([,:])\1{3,}", r"\1", text)
        text = re.sub(r"\.(?:[ \t]*\.){4,}", "...", text)
    text = _DOUBLE.sub(_collapse_word, text)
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
        for period in range(1, min(24, (len(words) - i) // 2) + 1):
            copies = 4 if period <= 2 else 3
            if period == 2 and ":" in (units[i][1], units[i + 1][1]):
                copies = 3
            if period >= 3 and (
                units[i + period - 1][1] in {".", "!", "?", "。", "！", "？", ","}
                or (i and i + 2 * period < len(words))
            ):
                copies = 2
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
