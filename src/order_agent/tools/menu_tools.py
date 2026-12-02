"""Tools for what the caller wants: an order status, or something out of scope."""

from livekit.agents import function_tool

from order_agent.tools.common import CallContext, log_result


# Called at the opening "how can I help" (or after an order was found) when the
# caller wants an order status. Starts asking for the order number; if the caller
# already said it, it is checked and read back straight away.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def start_order_status(
    context: CallContext, characters: str = "", zip_code: str = ""
) -> str:
    """The caller wants to check the status of an order (or of another order).

    Args:
        characters: The order number, only if the caller already said it in this
            turn: exactly the letters and digits they said, in order, as plain
            characters (e.g. "AB12CD34"). Otherwise leave empty.
        zip_code: The zip code, only if the caller also said one in this turn.
    """
    c = context.userdata
    return log_result(
        "start_order_status",
        c,
        # The model may send null for "not said"; treat it as empty.
        c.start_order_status(characters or "", zip_code or ""),
    )


# Called at the opening question or after an order was found when the caller
# asks about anything other than order status. Code counts it, tells the model to
# decline without giving information, and ends the call after too many.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state).
@function_tool
async def report_off_topic(context: CallContext) -> str:
    """The caller asked about or said something other than checking an order's
    status: any other topic, question, request, or small talk. Don't answer it.
    Not for a plain greeting or "hello?"; use report_no_request for those."""
    c = context.userdata
    return log_result("report_off_topic", c, c.report_off_topic())


# Called at the opening question when the caller only greeted, checked the line,
# or said filler or noise, without saying what they need. Not off-topic: code
# counts it separately and the model invites the caller to say what they need.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state).
@function_tool
async def report_no_request(context: CallContext) -> str:
    """The caller only greeted you, checked you were there ("hello?"), or said
    filler or something unclear, without saying what they need."""
    c = context.userdata
    return log_result("report_no_request", c, c.report_no_request())
