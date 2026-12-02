"""Tools for the zip code. Confirming it also looks the order up."""

from livekit.agents import function_tool

from order_agent.tools.common import CallContext, log_result


# Called by the model when the caller says a zip code. The call state checks it
# and returns either a read-back or a counted miss.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def record_zip_code(context: CallContext, characters: str) -> str:
    """Report the zip code the caller just said, so the system can check it.

    Args:
        characters: Exactly the digits the caller said, as plain digits
            (e.g. "94107"), even if the length looks wrong.
    """
    c = context.userdata
    return log_result("record_zip_code", c, c.record_zip(characters))


# Called when the caller agrees with the zip-code read-back. Once both values are
# confirmed, it looks the order up in the same turn, so the reply gives the result
# (found, not found, or handing off).
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def confirm_zip_code(context: CallContext) -> str:
    """The caller agreed that the zip code read back is correct."""
    c = context.userdata
    result = c.confirm_zip()
    if c.zip_code is not None:
        # Both values confirmed: look the order up now, so this reply tells the
        # result (found, not found, or handing off).
        result = await c.lookup()
    return log_result("confirm_zip_code", c, result)


# Called when the caller says the zip-code read-back is wrong without giving the
# fix. The pending zip code is discarded and asked for again.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def reject_zip_code(context: CallContext) -> str:
    """The caller said the zip code read back is wrong, without giving the fix."""
    c = context.userdata
    return log_result("reject_zip_code", c, c.reject_zip())
