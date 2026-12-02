"""Tools for the order number. Each hands the model's interpretation to the call
state, which checks it and returns facts."""

from livekit.agents import function_tool

from order_agent.tools.common import CallContext, log_result


# Called by the model when the caller says an order number (also at the confirm
# step with a whole new number, or instead of answering a rep offer). The call
# state checks it and returns either a read-back or a counted miss.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def record_order_number(
    context: CallContext, characters: str, zip_code: str = ""
) -> str:
    """Report the order number the caller just said, so the system can check it.

    Args:
        characters: Exactly the letters and digits the caller said, in order, as
            plain characters (e.g. "AB12CD34"), even if the length looks wrong.
        zip_code: The zip code, only if the caller also said one in the same turn.
    """
    c = context.userdata
    return log_result("record_order_number", c, c.record_order(characters, zip_code))


# Called when the caller agrees with the order-number read-back. The call state
# accepts the yes only after a full read-back, then saves the number and moves on
# to the zip code (reading back one already heard).
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def confirm_order_number(context: CallContext, zip_code: str = "") -> str:
    """The caller agreed that the order number read back is correct.

    Args:
        zip_code: The zip code as plain digits, only if the caller also said it
            in this same turn (e.g. "yes, and the zip is 1 0 0 0 1").
    """
    c = context.userdata
    return log_result("confirm_order_number", c, c.confirm_order(zip_code))


# Called when the caller says the order-number read-back is wrong without giving
# the fix. The pending number is discarded and asked for again.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def reject_order_number(context: CallContext) -> str:
    """The caller said the order number read back is wrong, without giving the fix."""
    c = context.userdata
    return log_result("reject_order_number", c, c.reject_order())


# Offered only at the zip-code steps, when the caller wants to change the already
# confirmed order number. A new number that passes the checks is read back; with
# none, the call goes back to asking for it.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def change_order_number(context: CallContext, characters: str = "") -> str:
    """The caller says their ORDER NUMBER (not the zip code) is wrong and wants to
    change it.

    Args:
        characters: The new order number as plain letters and digits, only if the
            caller said it in this turn; otherwise leave empty.
    """
    c = context.userdata
    return log_result("change_order_number", c, c.change_order(characters))


# Called when the caller fixes one character of a read-back ("the fourth one is
# M"). The call state checks the position and that the caller said that character,
# then reads the whole corrected value back.
# context: the call's RunContext; context.userdata is this call's OrderCapture
# (the call state). The other parameters are described for the model in the
# docstring.
@function_tool
async def correct_character(
    context: CallContext, field: str, position: int, character: str
) -> str:
    """The caller said exactly which single character of the value just read back is wrong.

    Args:
        field: "order" for the order number, "zip" for the zip code.
        position: 1-based position the caller named, e.g. 4 for "the fourth character".
        character: The character it should be, as one plain letter or digit, e.g. "M".
    """
    c = context.userdata
    result = c.correct_character(field, position, character)
    return log_result(f"correct_character({field},{position},{character})", c, result)
