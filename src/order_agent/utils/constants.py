"""Settings and limits shared across the order agent."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Must match room_config.agents[].agent_name in telephony/dispatch-rule.json
AGENT_NAME = "order-agent"

# The persona file: identity, voice, tone and phrasing. Set PERSONA_FILE to use another.
PERSONA_FILE = Path(
    os.environ.get("PERSONA_FILE", PROJECT_ROOT / "config" / "persona.yaml")
)

# Models. See https://docs.livekit.io/agents/models/ for what's available.
# The TTS model and voice are part of the persona (config/persona.yaml).
LLM_MODEL = "google/gemma-4-31b-it"
STT_MODEL = "assemblyai/assemblyai-stt-3-7-realtime-agent"
# Bias speech recognition toward the spelling alphabet callers use for order numbers.
STT_KEYTERMS = ["order number", "zip code", "alpha", "bravo", "charlie"]

# Seconds of silence (neither side speaking) before the call flow reacts.
SILENCE_TIMEOUT_S = 10.0
# A read-back reply that misses the exact spelling is regenerated this many times.
READ_BACK_RETRIES = 1

ORDER_LEN = 8
ZIP_LEN = 5

# Retry limits. Each counts re-asks after the first question; the next miss escalates.
MAX_SILENCE_REASKS = 2  # caller silent while we wait for a value -> then offer a rep
MAX_UNCLEAR_REASKS = 2  # no value in the caller's words -> then offer a rep
MAX_INVALID_REASKS = 3  # value heard clearly but wrong format -> then hand off to a rep
MAX_LOOKUP_RETRIES = 1  # confirmed values but no order found -> then hand off to a rep
MAX_IDLE_CHECK_INS = 2  # silence at any other step -> then say goodbye and hang up
# Off-topic requests (anything but order status) redirected per call, counted over the
# whole call. The next one gets a polite goodbye and the call ends.
MAX_OFF_TOPIC_REDIRECTS = 2
# Rep offers per call. Once the caller has declined this many, the next time a limit
# is reached the agent says a polite goodbye and ends the call instead of offering
# again (which would otherwise repeat forever).
MAX_REP_OFFERS = 1

# Seconds after the caller stops speaking before their turn can end. Above the SDK's
# 0.5 s default so slow phone-line speech recognition finishes first; otherwise the
# order-number check runs on a cut-off transcript.
ENDPOINTING_MIN_DELAY_S = 0.8

# Where stub handoffs to a service rep are recorded (one JSON object per line).
HANDOFF_LOG = PROJECT_ROOT / "logs" / "handoffs.jsonl"
