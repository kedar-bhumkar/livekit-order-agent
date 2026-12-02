"""Offline tests of the spelling checks: was a value said, and was it read back."""

import pytest

from order_agent.utils.spelling import contains_read_back, was_said


@pytest.mark.parametrize(
    ("value", "text", "ok"),
    [
        ("AB12CD34", "A B 1 2 C D 3 4", True),
        ("AB12CD34", "my order number is a b 1 2 c d 3 4", True),
        ("AB12CD34", "alpha bravo one two charlie delta three four", True),
        ("AB12CD34", "A as in alpha, B for bravo, 1 2 C D 3 4", True),
        ("XK9M2P7Q", "X as in x-ray K 9 M 2 P 7 Q", True),
        ("AB11CD34", "A B double one C D 3 4", True),
        ("94107", "nine four one oh seven", True),
        ("AB12CD34", "A B 1 2 C D 3", False),  # model added a character
        ("AB12CD99", "A B 1 2 C D 3 4", False),  # model changed characters
        ("AB12CD34", "uh blorp fizzle", False),
    ],
)
def test_was_said(value: str, text: str, ok: bool) -> None:
    assert was_said(value, text) is ok


def test_contains_read_back_ignores_case_punctuation_and_tags() -> None:
    reply = (
        '<expr type="expression" label="calm"/> Okay, so that\'s a as in Alpha, '
        "B as in bravo... one, two. Is that right?"
    )
    assert contains_read_back(reply, "AB12")
    assert not contains_read_back("So that's A B 1 2?", "AB12")
