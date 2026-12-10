"""Korean Hangul to spoken-liaison Romanization (1:1 port of Android KoreanRomanizer.kt)."""

from __future__ import annotations

import re

_HANGUL_BASE = 0xAC00
_HANGUL_END = 0xD7A3
_MEDIAL_COUNT = 21
_FINAL_COUNT = 28

# 19 initial consonants (초성)
_INITIALS = (
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp",
    "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h",
)

# 21 medial vowels (중성)
_MEDIALS = (
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye",
    "o", "wa", "wae", "oe", "yo", "u", "wo", "we",
    "wi", "yu", "eu", "ui", "i",
)

# 28 final consonants (종성)
_FINALS = (
    "", "k", "k", "k", "n", "n", "n", "t",
    "l", "k", "m", "p", "l", "l", "p", "l",
    "m", "p", "p", "t", "t", "ng", "t", "t",
    "k", "t", "p", "",
)

# Map single final consonant index -> initial consonant index for spoken liaison before ㅇ(11)
_LIAISON_MAP = {
    1: 0,    # ㄱ
    2: 1,    # ㄲ
    4: 2,    # ㄴ
    7: 3,    # ㄷ
    8: 5,    # ㄹ
    16: 6,   # ㅁ
    17: 7,   # ㅂ
    19: 9,   # ㅅ
    20: 10,  # ㅆ
    22: 12,  # ㅈ
    23: 14,  # ㅊ
    24: 15,  # ㅋ
    25: 16,  # ㅌ
    26: 17,  # ㅍ
}

_MULTI_SPACE_RE = re.compile(r" {2,}")


def contains_hangul(text: str) -> bool:
    return any(_HANGUL_BASE <= ord(ch) <= _HANGUL_END for ch in text)


def romanize(text: str) -> str:
    if not text:
        return ""

    out: list[str] = []
    run: list[list[int]] = []  # [initial, medial, final_c]

    def flush_run() -> None:
        if not run:
            return
        # Apply spoken liaison (연음): C_final + ㅇ_initial -> move C to next onset
        for i in range(len(run) - 1):
            curr = run[i]
            nxt = run[i + 1]
            if nxt[0] == 11:  # silent ㅇ
                moved_initial = _LIAISON_MAP.get(curr[2])
                if moved_initial is not None:
                    curr[2] = 0
                    nxt[0] = moved_initial
                elif curr[2] == 27:  # silent ㅎ before vowel
                    curr[2] = 0

        for i, syl in enumerate(run):
            prev_final = run[i - 1][2] if i > 0 else 0
            if syl[0] == 5 and prev_final == 8:
                onset = "l"  # ㄹ + ㄹ -> ll
            else:
                onset = _INITIALS[syl[0]]
            out.append(onset)
            out.append(_MEDIALS[syl[1]])
            out.append(_FINALS[syl[2]])
        run.clear()

    for ch in text:
        code = ord(ch)
        if _HANGUL_BASE <= code <= _HANGUL_END:
            idx = code - _HANGUL_BASE
            initial = idx // (_MEDIAL_COUNT * _FINAL_COUNT)
            medial = (idx % (_MEDIAL_COUNT * _FINAL_COUNT)) // _FINAL_COUNT
            final_c = idx % _FINAL_COUNT
            run.append([initial, medial, final_c])
        else:
            flush_run()
            out.append(ch)
    flush_run()

    return _MULTI_SPACE_RE.sub(" ", "".join(out)).strip()
