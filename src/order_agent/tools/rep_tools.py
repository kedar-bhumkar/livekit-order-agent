"""Tools for turns with no value, and for a service representative."""

from livekit.agents import function_tool

from order_agent.tools.common import CallContext, log_result


# Called at the order-number and zip-code steps when the caller's turn had no
# value in it. Counts an unclear turn; the reply answers any question and asks
# again, or offers a rep after too many.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def report_no_value(context: CallContext) -> str:
    """The caller's last turn contained no order number or zip code: a question,
    noise, filler, or something unrelated. Answer any question in your reply."""
    c = context.userdata
    return log_result("report_no_value", c, c.report_no_value())


# Allowed at every step: the caller asked for a person. Hands off right away.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def request_rep(context: CallContext) -> str:
    """The caller asked to speak with a person, a representative, a human, or an agent."""
    c = context.userdata
    return log_result("request_rep", c, c.request_rep())


# Called when the caller accepts an offered rep. Hands off and ends the call after
# the final words.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def accept_rep(context: CallContext) -> str:
    """The caller wants to be connected with a service representative."""
    c = context.userdata
    return log_result("accept_rep", c, c.accept_rep())


# Called when the caller turns an offered rep down. Goes back to asking for the
# same value, with fresh attempts.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def decline_rep(context: CallContext) -> str:
    """The caller does not want a service representative and will keep trying here."""
    c = context.userdata
    return log_result("decline_rep", c, c.decline_rep())
