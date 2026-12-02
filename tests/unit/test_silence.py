"""Offline test that the silence handler re-arms the timer and asks the call state."""

from livekit.agents import UserStateChangedEvent

from order_agent.agent.session import watch_silence
from order_agent.models.call import Step
from order_agent.service.order_capture import OrderCapture


class FakeSession:
    def __init__(self) -> None:
        self.handlers = {}
        self.resets = 0
        self.replies: list[str] = []

    def on(self, event, handler):
        self.handlers[event] = handler

    def reset_away_timer(self) -> None:
        self.resets += 1

    def generate_reply(self, instructions: str, **_) -> None:
        self.replies.append(instructions)

    def emit_state(self, new_state: str) -> None:
        self.handlers["user_state_changed"](
            UserStateChangedEvent(old_state="listening", new_state=new_state)
        )


def test_each_away_asks_the_call_state_and_rearms_timer() -> None:
    session, capture = FakeSession(), OrderCapture(step=Step.ORDER)
    watch_silence(session, capture)

    session.emit_state("away")
    session.emit_state("speaking")  # not silence
    session.emit_state("away")
    assert session.resets == 2 and capture.silences == 2
    assert len(session.replies) == 2 and "check-in 2" in session.replies[1]
