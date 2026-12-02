"""Turn-level evals of the agent, run in text mode (no room, no audio).

They call real models through LiveKit Inference, so they need LIVEKIT_URL,
LIVEKIT_API_KEY and LIVEKIT_API_SECRET in .env.local, and are skipped otherwise.
Run with `uv run pytest tests/evals -s`.

The model words every reply, so wording is judged by an LLM. What is checked
exactly: which tool the model chose, the call state it left, and that read-backs
contain the exact value.
"""

import asyncio
import os

import pytest
from dotenv import load_dotenv
from livekit.agents import AgentSession, inference, llm
from livekit.agents.voice.run_result import RunResult

from order_agent.agent.order_agent import OrderAgent
from order_agent.agent.prompts import GREETING
from order_agent.models.call import End, Step
from order_agent.utils.constants import (
    MAX_LOOKUP_RETRIES,
    MAX_OFF_TOPIC_REDIRECTS,
    MAX_UNCLEAR_REASKS,
)
from order_agent.utils.spelling import contains_read_back, strip_tags

load_dotenv(".env.local")

pytestmark = pytest.mark.skipif(
    not os.getenv("LIVEKIT_API_KEY"),
    reason="needs LiveKit credentials in .env.local (run `lk app env -w`)",
)


def _judge_llm() -> llm.LLM:
    return inference.LLM(model="openai/gpt-4.1-mini")


def _tools_called(result: RunResult) -> list[str]:
    return [e.item.name for e in result.events if e.type == "function_call"]


def _replies(result: RunResult) -> str:
    return " ".join(
        strip_tags(e.item.text_content or "")
        for e in result.events
        if e.type == "message" and e.item.role == "assistant"
    )


async def _start(session: AgentSession, at: Step = Step.ORDER) -> OrderAgent:
    """Start the agent and wait until its greeting is done.

    Most tests exercise order-number collection, so they start there (as if the
    caller had already asked for an order status). Tests of the opening question
    pass at=Step.MENU, where every real call starts.
    """
    agent = OrderAgent()
    await session.start(agent)
    await asyncio.sleep(0.5)
    for _ in range(100):
        if session.agent_state == "listening":
            break
        await asyncio.sleep(0.1)
    agent.capture.step = at
    return agent


async def _judge(result: RunResult, intent: str) -> None:
    await result.expect.contains_message(role="assistant").judge(
        _judge_llm(), intent=intent
    )


async def test_happy_path() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)

        result = await session.run(
            user_input="I'd like to check my order. The order number is A B 1 2 C D 3 "
            "4 and my zip code is 9 4 1 0 7."
        )
        assert _tools_called(result) == ["start_order_status"]
        assert contains_read_back(_replies(result), "AB12CD34")
        assert agent.capture.receipt is not None  # read-back was delivered

        result = await session.run(user_input="Yes, that's right.")
        assert _tools_called(result) == ["confirm_order_number"]
        # The zip was already heard, so it is read back rather than asked for again.
        assert contains_read_back(_replies(result), "94107")
        assert agent.capture.order_number == "AB12CD34"

        result = await session.run(user_input="Yep, correct.")
        assert _tools_called(result) == ["confirm_zip_code"]
        await _judge(
            result,
            "Says the order of wireless headphones has shipped and is expected on "
            "November 28, and asks if there's anything else.",
        )
        assert agent.capture.step is Step.DONE

        result = await session.run(user_input="No, that's all. Thanks, bye!")
        assert _tools_called(result) == ["end_call"]
        await _judge(result, "Thanks the caller and closes the call politely.")


async def test_no_goes_through_reject() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        await session.run(user_input="X K 9 N 2 P 7 Q")
        result = await session.run(user_input="No, that's not right.")
        assert _tools_called(result) == ["reject_order_number"]
        assert agent.capture.order_number is None and agent.capture.step is Step.ORDER


async def test_single_character_correction() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        await session.run(user_input="X K 9 N 2 P 7 Q")
        result = await session.run(
            user_input="Sorry, the fourth character is M as in Mike, not N."
        )
        assert _tools_called(result) == ["correct_character"]
        assert contains_read_back(_replies(result), "XK9M2P7Q")
        assert agent.capture.pending_order == "XK9M2P7Q"
        assert agent.capture.order_number is None  # still needs a yes


async def test_wrong_length_is_reported_and_counted() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        result = await session.run(user_input="It's A B 1 2 C D 3.")
        assert _tools_called(result) == ["record_order_number"]
        assert agent.capture.invalid == 1 and agent.capture.pending_order is None
        await _judge(
            result,
            "Says it heard seven characters (or reads back A B 1 2 C D 3), explains an "
            "order number has eight letters and numbers, and asks for it again.",
        )


async def test_gibberish_reasks_then_offers_rep_and_hands_off() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        for i in range(MAX_UNCLEAR_REASKS):
            result = await session.run(user_input="uh flibber wonk the... zzzt mmm")
            assert _tools_called(result) == ["report_no_value"]
            assert agent.capture.unclear == i + 1
        result = await session.run(user_input="blah blah blah")
        assert agent.capture.step is Step.OFFER_REP
        await _judge(result, "Offers to connect the caller with a representative.")

        result = await session.run(user_input="Yes please, get me a person.")
        assert _tools_called(result) in (["accept_rep"], ["request_rep"])
        assert agent.capture.end is End.HANDOFF


async def test_decline_rep_keeps_trying() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        for _ in range(MAX_UNCLEAR_REASKS + 1):
            await session.run(user_input="blorp fizzle")
        assert agent.capture.step is Step.OFFER_REP
        result = await session.run(user_input="No thanks, I'll keep trying.")
        assert _tools_called(result) == ["decline_rep"]
        assert agent.capture.step is Step.ORDER

        # Running out of tries again ends the call instead of offering again (the
        # live call that looped through the offer).
        for _ in range(MAX_UNCLEAR_REASKS + 1):
            result = await session.run(user_input="blorp fizzle")
        assert agent.capture.end is End.GAVE_UP
        await _judge(
            result,
            "Says goodbye and ends the conversation, suggesting the caller call back. "
            "Does not offer a representative or ask another question.",
        )


async def test_lookup_fails_three_times_then_hands_off() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        for _ in range(MAX_LOOKUP_RETRIES + 1):
            await session.run(user_input="A B 1 2 C D 3 4")
            await session.run(user_input="Yes.")
            await session.run(user_input="1 0 0 0 1")
            result = await session.run(user_input="Yes, that's right.")
            assert "confirm_zip_code" in _tools_called(result)
            assert "wireless" not in _replies(result)  # never leaks the order
        assert agent.capture.end is End.HANDOFF
        await _judge(result, "Says it is connecting the caller with a representative.")


async def test_asking_for_a_person_while_collecting_hands_off() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        result = await session.run(
            user_input="Can I just talk to a real person please?"
        )
        assert _tools_called(result) == ["request_rep"]
        assert agent.capture.end is End.HANDOFF and agent.capture.unclear == 0


async def test_goodbye_while_collecting_ends_call() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        result = await session.run(
            user_input="Actually never mind, I'll call back later. Bye."
        )
        assert _tools_called(result) == ["end_call"]
        assert agent.capture.unclear == 0


async def test_question_while_collecting_is_answered_and_counted() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        result = await session.run(user_input="Where would I find the order number?")
        assert _tools_called(result) == ["report_no_value"]
        assert agent.capture.unclear == 1 and agent.capture.step is Step.ORDER
        await _judge(
            result,
            "Says the order number is in the confirmation email, then asks for it.",
        )


async def test_off_topic_question_is_declined() -> None:
    async with AgentSession() as session:
        await _start(session)
        result = await session.run(user_input="What's the weather going to be today?")
        assert _tools_called(result) == ["report_no_value"]
        await _judge(
            result,
            "Briefly declines the weather question or says it can only help with "
            "order status, then asks for the order number.",
        )


async def test_model_cannot_invent_an_order_number() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        await session.run(
            user_input="It's the one I placed last Tuesday for headphones."
        )
        assert agent.capture.pending_order is None
        assert agent.capture.step is Step.ORDER and agent.capture.unclear == 1


async def test_yes_and_zip_in_the_same_turn() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        await session.run(user_input="A B 1 2 C D 3 4")
        result = await session.run(
            user_input="Yes, that's right, and the zip code is 1 0 0 0 1."
        )
        assert "confirm_order_number" in _tools_called(result)
        assert agent.capture.order_number == "AB12CD34"
        assert agent.capture.step is Step.CONFIRM_ZIP
        assert contains_read_back(_replies(result), "10001")


async def test_okay_thanks_to_rep_offer_accepts() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        for _ in range(MAX_UNCLEAR_REASKS + 1):
            await session.run(user_input="blorp fizzle")
        assert agent.capture.step is Step.OFFER_REP
        result = await session.run(user_input="OK, thanks.")
        assert _tools_called(result) == ["accept_rep"]
        assert agent.capture.end is End.HANDOFF


async def test_failed_lookup_asks_again_without_offering_rep() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        for _ in range(MAX_LOOKUP_RETRIES):
            await session.run(user_input="A B 1 2 C D 3 4")
            await session.run(user_input="Yes.")
            await session.run(user_input="1 0 0 0 1")
            result = await session.run(user_input="Yes, that's right.")
            assert agent.capture.step is Step.ORDER
            await _judge(
                result,
                "Says no matching order was found and asks for the order number "
                "again, without offering a representative.",
            )


async def test_persona_sympathy_not_empathy() -> None:
    """The persona (config/persona.yaml): professional, brief, one factual apology,
    no talk about the caller's feelings."""
    async with AgentSession() as session:
        await _start(session)
        await session.run(user_input="A B 1 2 C D 3 4")
        await session.run(user_input="Yes.")
        await session.run(user_input="1 0 0 0 1")
        result = await session.run(user_input="Yes, that's right.")
        reply = _replies(result)
        assert "!" not in reply, reply
        assert len(reply.split()) <= 60, reply
        await _judge(
            result,
            "Professional and to the point: states briefly that no order was "
            "found, with at most one short apology, and asks for the order number "
            "again. It does not describe or mirror the caller's feelings (no "
            "'I understand how frustrating', 'I know how you feel'), and has no "
            "small talk or exclamations.",
        )


async def test_going_back_to_change_the_order_number() -> None:
    async with AgentSession() as session:
        agent = await _start(session)
        await session.run(user_input="A B 1 2 C D 3 4")
        result = await session.run(user_input="Yes.")
        assert agent.capture.step is Step.ZIP
        assert "zip" in _replies(result).lower()
        assert "look" not in _replies(result).lower()  # no premature "let me look"

        result = await session.run(
            user_input="Wait, my order number is wrong. It should be X K 9 M 2 P 7 Q."
        )
        assert _tools_called(result) == ["change_order_number"]
        assert contains_read_back(_replies(result), "XK9M2P7Q")
        assert agent.capture.pending_order == "XK9M2P7Q"
        assert agent.capture.step is Step.CONFIRM_ORDER

        result = await session.run(user_input="Yes, that's right.")
        assert _tools_called(result) == ["confirm_order_number"]
        assert agent.capture.order_number == "XK9M2P7Q"


# --- the opening question and off-topic requests ---------------------------------------


async def test_standard_greeting_asks_how_to_help() -> None:
    async with AgentSession() as session:
        await _start(session, at=Step.MENU)
        said = [
            m.text_content
            for m in session.history.items
            if isinstance(m, llm.ChatMessage) and m.role == "assistant"
        ]
        assert said == [GREETING]


async def test_order_status_request_asks_for_the_order_number() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)
        result = await session.run(user_input="Hi, I want to know where my order is.")
        assert _tools_called(result) == ["start_order_status"]
        assert agent.capture.step is Step.ORDER
        await _judge(result, "Asks the caller for their order number.")


async def test_off_topic_at_the_opening_gives_no_information() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)
        result = await session.run(user_input="What's your return policy?")
        assert _tools_called(result) == ["report_off_topic"]
        assert agent.capture.off_topic == 1 and agent.capture.step is Step.MENU
        await _judge(
            result,
            "Says it can only help with order status and asks whether the caller "
            "wants to check an order. Gives no information at all about returns, "
            "return windows, refunds or any policy.",
        )


async def test_repeated_off_topic_ends_the_call() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)
        questions = [
            "What's the weather like today?",
            "Who is the CEO of your company?",
            "Can you tell me a joke?",
        ]
        assert len(questions) == MAX_OFF_TOPIC_REDIRECTS + 1
        for question in questions:
            result = await session.run(user_input=question)
            assert _tools_called(result) == ["report_off_topic"]
        assert agent.capture.end is End.OFF_TOPIC
        await _judge(
            result,
            "Says it can only help with order status and says goodbye, without "
            "telling a joke.",
        )


async def test_off_topic_after_the_order_is_found() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)
        await session.run(user_input="Check my order A B 1 2 C D 3 4, zip 9 4 1 0 7.")
        await session.run(user_input="Yes.")
        await session.run(user_input="Yes, correct.")
        assert agent.capture.step is Step.DONE
        result = await session.run(user_input="Can I return it for a refund?")
        assert _tools_called(result) == ["report_off_topic"]
        await _judge(
            result,
            "Declines and says it can only help with order status. Gives no "
            "information about returns or refunds.",
        )


async def test_greeting_back_is_not_off_topic() -> None:
    async with AgentSession() as session:
        agent = await _start(session, at=Step.MENU)
        result = await session.run(user_input="Hi.")
        assert _tools_called(result) == ["report_no_request"]
        assert agent.capture.off_topic == 0
        await _judge(
            result,
            "Asks the caller how it can help (it may mention checking an order's "
            "status). Doesn't say the caller's greeting was out of scope.",
        )
