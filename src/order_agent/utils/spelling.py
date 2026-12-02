"""Characters in spoken words: checking what the caller said and spelling read-backs.

These are structure checks, not intent: they never decide what the caller meant.
"""

import re

_SPOKEN = {
    "ALPHA": "A", "ALFA": "A", "BRAVO": "B", "CHARLIE": "C", "DELTA": "D",
    "ECHO": "E", "FOXTROT": "F", "GOLF": "G", "HOTEL": "H", "INDIA": "I",
    "JULIET": "J", "JULIETT": "J", "KILO": "K", "LIMA": "L", "MIKE": "M",
    "NOVEMBER": "N", "OSCAR": "O", "PAPA": "P", "QUEBEC": "Q", "ROMEO": "R",
    "SIERRA": "S", "TANGO": "T", "UNIFORM": "U", "VICTOR": "V",
    "WHISKEY": "W", "XRAY": "X", "YANKEE": "Y", "ZULU": "Z",
    "ZERO": "0", "OH": "0", "ONE": "1", "WON": "1", "TWO": "2", "TO": "2",
    "TOO": "2", "THREE": "3", "FOUR": "4", "FOR": "4", "FIVE": "5", "SIX": "6",
    "SEVEN": "7", "EIGHT": "8", "ATE": "8", "NINE": "9",
}  # fmt: skip
_READ_BACK_WORD = {
    "A": "alpha", "B": "bravo", "C": "charlie", "D": "delta", "E": "echo",
    "F": "foxtrot", "G": "golf", "H": "hotel", "I": "india", "J": "juliet",
    "K": "kilo", "L": "lima", "M": "mike", "N": "november", "O": "oscar",
    "P": "papa", "Q": "quebec", "R": "romeo", "S": "sierra", "T": "tango",
    "U": "uniform", "V": "victor", "W": "whiskey", "X": "x-ray",
    "Y": "yankee", "Z": "zulu",
}  # fmt: skip
_DIGIT_WORD = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}  # fmt: skip
_REPEAT = {"DOUBLE": 2, "TRIPLE": 3}


def heard_characters(text: str) -> str:
    """Every character the caller's words could stand for, in order.

    Deliberately generous ("for" gives F, O, R and 4; "oh" gives O, H and 0): it
    only has to show whether the characters the model reported were said at all,
    not decide what the caller meant.

    Args:
        text: what the caller said, as transcribed by speech-to-text.
    """
    text = re.sub(r"\b([Xx])[\s-]+[Rr][Aa][Yy]\b", "XRAY", text)
    out: list[str] = []
    repeat = 1
    for raw in re.findall(r"[A-Za-z0-9]+", text):
        tok = raw.upper()
        if tok in _REPEAT:
            repeat = _REPEAT[tok]
            continue
        chars = ""
        if len(tok) <= 3 or any(c.isdigit() for c in tok):
            chars += tok
        if tok in _SPOKEN:
            chars += _SPOKEN[tok] * repeat  # "double one" -> 11
        elif len(tok) == 1:
            chars = tok * repeat  # "double A" -> AA
        repeat = 1
        out.append(chars)
    return "".join(out)


def was_said(value: str, caller_text: str) -> bool:
    """Whether every character of `value` appears in the caller's words in the same
    order (other characters may sit in between). Rejects values the model
    invented or altered: "AB12CD34" passes for "a b one two c d three four" but
    not for "uh blorp fizzle".

    Args:
        value: the cleaned value the model reported, e.g. "AB12CD34".
        caller_text: the caller's words it must come from: one message, or
            several joined together.
    """
    it = iter(heard_characters(caller_text))
    return all(ch in it for ch in value)


def spell(value: str) -> str:
    """Turns a value into the words used to read it back: letters with the spelling
    alphabet, digits as words ("AB1" -> "A as in alpha, B as in bravo, one").
    Read-backs are checked against exactly this text.

    Args:
        value: a cleaned value, e.g. "AB12": uppercase letters and digits
            only.
    """
    return ", ".join(
        f"{c} as in {_READ_BACK_WORD[c]}" if c.isalpha() else _DIGIT_WORD[c]
        for c in value
    )


def strip_tags(text: str) -> str:
    """Removes expressive-mode tags such as <expr type="expression" label="calm"/>,
    which the voice acts on but never says, so text checks only look at the
    spoken words.

    Args:
        text: a reply that may contain expressive-mode tags.
    """
    return re.sub(r"<[^>]*>", " ", text)


def _norm(text: str) -> str:
    """Normalizes text for comparison: tags removed, lowercased, and every run of
    punctuation or spaces collapsed into one space.

    Args:
        text: any reply or read-back text.
    """
    return " ".join(re.sub(r"[^a-z0-9]+", " ", strip_tags(text).lower()).split())


def contains_read_back(reply: str, value: str) -> bool:
    """Whether a reply contains the exact read-back of `value` (as made by spell),
    ignoring case, punctuation and expressive tags. Decides whether a reply must
    be regenerated and whether a read-back counts as delivered.

    Args:
        reply: the agent's reply text, which may include expressive tags.
        value: the cleaned value whose read-back must appear in it, e.g.
            "AB12CD34".
    """
    return _norm(spell(value)) in _norm(reply)


def clean_characters(characters: str | None) -> str:
    """Reduces a value the model reported to plain uppercase letters and digits ("
    ab-12 " -> "AB12"): the form in which values are checked, stored and looked
    up.

    Args:
        characters: a value as the model reported it, possibly with spaces,
            dashes or lowercase letters; None counts as empty.
    """
    return re.sub(r"[^A-Za-z0-9]", "", characters or "").upper()
