"""Every tool the agent can use. The agent offers only those for the current step."""

from order_agent.tools.menu_tools import (
    report_no_request,
    report_off_topic,
    start_order_status,
)
from order_agent.tools.order_tools import (
    change_order_number,
    confirm_order_number,
    correct_character,
    record_order_number,
    reject_order_number,
)
from order_agent.tools.rep_tools import (
    accept_rep,
    decline_rep,
    report_no_value,
    request_rep,
)
from order_agent.tools.zip_tools import (
    confirm_zip_code,
    record_zip_code,
    reject_zip_code,
)

ALL_TOOLS = [
    start_order_status,
    report_off_topic,
    report_no_request,
    record_order_number,
    confirm_order_number,
    reject_order_number,
    change_order_number,
    correct_character,
    record_zip_code,
    confirm_zip_code,
    reject_zip_code,
    report_no_value,
    request_rep,
    accept_rep,
    decline_rep,
]
