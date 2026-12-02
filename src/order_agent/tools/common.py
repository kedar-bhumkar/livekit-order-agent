"""Shared by the tools: the call state's type and result logging."""

from livekit.agents import RunContext

from order_agent.logger.log_setup import get_logger
from order_agent.service.order_capture import OrderCapture

logger = get_logger("tools")

# The call state is the session's userdata (set by OrderAgent when it starts).
CallContext = RunContext[OrderCapture]


def log_result(name: str, capture: OrderCapture, result: str) -> str:
    """Logs a tool's result together with the call state after it ran (step,
    confirmed order number and zip code), then returns the result unchanged so
    each tool can end with `return log_result(...)`.

    Args:
        name: the tool's name, with its arguments for correct_character.
        capture: the call state for this call (OrderCapture): steps,
            counters, pending and confirmed values, as it is after the tool
            ran.
        result: the facts the tool returns to the model (JSON).
    """
    logger.info(
        "%s -> %s | step=%s order=%s zip=%s",
        name, result, capture.step.value, capture.order_number, capture.zip_code,
    )  # fmt: skip
    return result
