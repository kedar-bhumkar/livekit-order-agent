"""Where a call is, and how it ends."""

from enum import Enum


class Step(Enum):
    MENU = "menu"  # asked "how can I help"; waiting to hear what the caller wants
    ORDER = "order"  # waiting for the order number
    CONFIRM_ORDER = "confirm_order"  # order number read back, waiting for yes/no
    ZIP = "zip"
    CONFIRM_ZIP = "confirm_zip"
    OFFER_REP = "offer_rep"  # offered a service rep, waiting for yes/no
    DONE = "done"  # order found; answering follow-ups
    ENDED = "ended"  # handing off or hanging up after the current speech


class End(Enum):
    HANDOFF = "handoff"  # transfer to a service rep
    SILENCE = "silence"  # caller went silent
    GAVE_UP = "gave_up"  # limits reached after the caller already declined a rep
    OFF_TOPIC = "off_topic"  # caller kept asking about things the agent can't help with
