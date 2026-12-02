"""The agent's persona: who it is, how it sounds and how it speaks.

Loaded from config/persona.yaml (or the file named by PERSONA_FILE) and turned into
a section of the system prompt.
"""

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class Voice(BaseModel):
    """The text-to-speech voice the caller hears."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # LiveKit Inference TTS model, e.g. "fishaudio/s2.1-pro".
    tts_model: str
    # The voice ID within that model.
    voice_id: str
    # True lets the model add emotion tags the voice acts out; False keeps an even,
    # neutral delivery.
    expressive: bool = False


class Persona(BaseModel):
    """Who the agent is and how it talks. Frozen: read once at startup."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    # Name the agent introduces itself with; empty for none.
    name: str = ""
    # What the agent is, used as "You are the <role>."
    role: str
    voice: Voice
    # Overall tone in a sentence or two.
    tone: str
    # Phrasing rules, one per item.
    style: list[str] = Field(default_factory=list)
    # How to respond when something goes wrong for the caller.
    sympathy: str
    # The standard greeting, spoken word for word at the start of every call.
    greeting: str
    # Instruction for the agent's last reply.
    goodbye: str

    def prompt_section(self) -> str:
        """Renders the persona as the system prompt's Identity and Persona sections.

        Returns:
            Markdown text starting with "# Identity", ready to put at the top of
            the instructions.
        """
        who = f"{self.name}, the {self.role}" if self.name else f"the {self.role}"
        lines = [
            "# Identity",
            f"You are {who}. Callers reach you by phone.",
            "",
            "# Persona and tone",
            f"Tone: {self.tone}",
            *(f"- {rule}" for rule in self.style),
            f"- {self.sympathy}",
        ]
        return "\n".join(lines)


def load_persona(path: Path) -> Persona:
    """Reads and validates a persona file.

    Args:
        path: the YAML persona file, normally config/persona.yaml.

    Returns:
        The validated Persona. A missing field, an unknown field or a wrong type
        raises an error at startup instead of during a call.
    """
    with path.open(encoding="utf-8") as f:
        return Persona.model_validate(yaml.safe_load(f))
