"""The persona file loads, validates, and reaches the system prompt."""

import pytest
from pydantic import ValidationError

from order_agent.agent.prompts import GREETING, INSTRUCTIONS, PERSONA
from order_agent.models.persona import Persona, load_persona
from order_agent.utils.constants import PERSONA_FILE


def test_shipped_persona_loads() -> None:
    persona = load_persona(PERSONA_FILE)
    assert persona.voice.tts_model
    assert persona.voice.voice_id
    assert persona.voice.expressive is False


def test_persona_is_in_the_system_prompt() -> None:
    assert INSTRUCTIONS.startswith("# Identity")
    assert PERSONA.tone in INSTRUCTIONS
    assert PERSONA.sympathy in INSTRUCTIONS
    for rule in PERSONA.style:
        assert rule in INSTRUCTIONS
    # The call rules still follow the persona.
    assert "# How the call works" in INSTRUCTIONS
    assert PERSONA.greeting == GREETING


def test_name_is_used_when_given() -> None:
    persona = load_persona(PERSONA_FILE).model_copy(update={"name": "Alex"})
    assert "You are Alex, the " in persona.prompt_section()


def test_unknown_or_missing_fields_are_rejected() -> None:
    good = load_persona(PERSONA_FILE).model_dump()
    with pytest.raises(ValidationError):
        Persona.model_validate({**good, "tonne": "typo"})
    del good["tone"]
    with pytest.raises(ValidationError):
        Persona.model_validate(good)
