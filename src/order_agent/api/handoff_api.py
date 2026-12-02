"""Handing a caller to a service representative.

STUB: records the handoff; the caller is then disconnected. LiveKit Phone Numbers
can't transfer calls. To transfer for real, connect a SIP trunk that supports it
(e.g. Twilio Elastic SIP) and replace this with a cold transfer
(TransferSIPParticipant) or the WarmTransferTask, keeping the call open.
"""

import json
from datetime import datetime, timezone

from order_agent.logger.log_setup import get_logger
from order_agent.service.order_capture import OrderCapture
from order_agent.utils.constants import HANDOFF_LOG

logger = get_logger("handoff")


def hand_off_to_rep(room_name: str, capture: OrderCapture) -> None:
    """Records that the caller should go to a service representative: why, the
    order number and zip code heard so far (confirmed or still pending), and
    each caller turn with its step, appended as one JSON line to
    logs/handoffs.jsonl. A stub: it doesn't transfer the call, and the caller is
    disconnected afterwards. A write failure is logged, never raised, so the
    call still ends cleanly.

    Args:
        room_name: the LiveKit room of this call, so the record can be
            matched to its recording and transcript.
        capture: the call state for this call (OrderCapture): steps,
            counters, pending and confirmed values. Supplies the handoff
            reason, the values heard so far, and the caller's turns.
    """
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "room": room_name,
        "reason": capture.handoff_reason,
        "order_number": capture.order_number or capture.pending_order,
        "zip_code": capture.zip_code or capture.pending_zip,
        "transcript_steps": capture.log,
    }
    logger.warning("HANDOFF to service rep requested: %s", capture.handoff_reason)
    try:
        HANDOFF_LOG.parent.mkdir(parents=True, exist_ok=True)
        with HANDOFF_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except OSError:
        logger.exception("could not write handoff record")
