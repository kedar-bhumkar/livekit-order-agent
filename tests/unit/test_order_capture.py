"""Offline tests of the call state: checks on the values the model reports, retry
limits, rep offers and handoffs, read-back receipts, and lookups. No network.

The model's part (what the caller meant, the wording) is covered by test_agent.py.
Here each test plays the model's tool calls directly."""

import json

from order_agent.models.call import End, Step
from order_agent.service.order_capture import OrderCapture
from order_agent.utils.constants import (
    MAX_INVALID_REASKS,
    MAX_LOOKUP_RETRIES,
    MAX_OFF_TOPIC_REDIRECTS,
    MAX_REP_OFFERS,
    MAX_SILENCE_REASKS,
    MAX_UNCLEAR_REASKS,
)
from order_agent.utils.spelling import spell


def facts(result: str) -> dict:
    return json.loads(result)


def caller(c: OrderCapture, text: str) -> None:
    c.on_caller_message(text)


def hear_read_back(c: OrderCapture, interrupted: bool = False) -> None:
    """The agent's read-back reply finishes playing."""
    assert c.read_back_due
    c.on_agent_message(f"Okay, I have {spell(c.read_back_due)}. Right?", interrupted)


def record_order(c: OrderCapture, said: str, value: str, zip_code: str = "") -> dict:
    caller(c, said)
    return facts(c.record_order(value, zip_code))


def test_results_are_facts_not_sentences() -> None:
    c = OrderCapture(step=Step.ORDER)
    out = record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    assert out["result"] == "read_back" and out["read_back"] == spell("AB12CD34")


# --- happy path --------------------------------------------------------------------


async def test_happy_path() -> None:
    c = OrderCapture(step=Step.ORDER)
    assert record_order(c, "It's A B 1 2 C D 3 4", "AB12CD34")["result"] == "read_back"
    assert c.step is Step.CONFIRM_ORDER and c.order_number is None  # not saved yet
    hear_read_back(c)
    caller(c, "yes")
    out = facts(c.confirm_order())
    assert out["result"] == "order_number_saved" and "zip code" in out["next"]
    assert c.order_number == "AB12CD34" and c.step is Step.ZIP
    caller(c, "9 4 1 0 7")
    assert facts(c.record_zip("94107"))["read_back"] == spell("94107")
    hear_read_back(c)
    caller(c, "correct")
    assert facts(c.confirm_zip())["result"] == "zip_code_saved"
    out = facts(await c.lookup())
    assert out["result"] == "order_found" and out["item"] == "wireless headphones"
    assert c.step is Step.DONE and c.end is None


async def test_both_values_at_once() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "order A B 1 2 C D 3 4, zip 9 4 1 0 7", "AB12CD34", "94107")
    assert c.pending_zip == "94107"
    hear_read_back(c)
    caller(c, "yes")
    assert facts(c.confirm_order())["read_back"] == spell("94107")
    assert c.step is Step.CONFIRM_ZIP
    hear_read_back(c)
    caller(c, "yes")
    c.confirm_zip()
    assert facts(await c.lookup())["result"] == "order_found"


# --- read-back receipts --------------------------------------------------------------


def test_yes_does_not_count_if_read_back_was_cut_off() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c, interrupted=True)
    caller(c, "yes")
    out = facts(c.confirm_order())
    assert out["result"] == "not_confirmed" and "in full" in out["reason"]
    assert out["read_back"] == spell("AB12CD34") and c.order_number is None
    assert c.read_back_due == "AB12CD34"  # it must be read again


def test_yes_must_come_after_the_read_back() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c)
    out = facts(c.confirm_order())  # same caller turn as the read-back
    assert out["result"] == "not_confirmed" and c.order_number is None


def test_read_back_without_the_exact_value_is_not_a_receipt() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    c.on_agent_message("Got it, is that right?", interrupted=False)
    caller(c, "yes")
    assert facts(c.confirm_order())["result"] == "not_confirmed"


def test_correction_needs_a_new_read_back() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "X K 9 N 2 P 7 Q", "XK9N2P7Q")
    hear_read_back(c)
    caller(c, "the fourth one is M as in Mike")
    out = facts(c.correct_character("order", 4, "M"))
    assert out["read_back"] == spell("XK9M2P7Q") and c.pending_order == "XK9M2P7Q"
    assert facts(c.confirm_order())["result"] == "not_confirmed"  # old receipt void
    hear_read_back(c)
    caller(c, "yes")
    assert facts(c.confirm_order())["result"] == "order_number_saved"


def test_correction_is_checked() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "X K 9 N 2 P 7 Q", "XK9N2P7Q")
    caller(c, "the fourth is M")
    assert "error" in facts(c.correct_character("order", 9, "M"))
    assert "error" in facts(c.correct_character("order", 1, "MM"))
    assert "error" in facts(c.correct_character("order", 4, "Z"))  # not said
    assert "error" in facts(c.correct_character("zip", 1, "5"))  # wrong step


# --- the model can't invent values ---------------------------------------------------


def test_value_not_in_callers_words_counts_as_a_miss() -> None:
    c = OrderCapture(step=Step.ORDER)
    out = record_order(c, "uh my order is the one from last week", "AB12CD34")
    assert out["result"] == "ask_again" and "not in what the caller said" in out["note"]
    assert c.unclear == 1 and c.pending_order is None


def test_value_spread_over_two_turns_is_accepted() -> None:
    c = OrderCapture(step=Step.ORDER)
    caller(c, "A B 1 2")
    assert facts(c.report_no_value())["result"] == "ask_again"
    out = record_order(c, "C D 3 4", "AB12CD34")
    assert out["result"] == "read_back"


# --- silence while asking: re-ask twice, then offer a rep ----------------------------


def test_silence_reasks_then_offers_rep_then_hangs_up() -> None:
    c = OrderCapture(step=Step.ORDER)
    for i in range(MAX_SILENCE_REASKS):
        assert f"check-in {i + 1}" in c.on_silence() and c.step is Step.ORDER
    assert "offer_rep" in c.on_silence() and c.step is Step.OFFER_REP
    assert "goodbye" in c.on_silence()  # no answer to the offer
    assert c.end is End.SILENCE and c.step is Step.ENDED
    assert c.on_silence() == ""


def test_speaking_resets_silence_count() -> None:
    c = OrderCapture(step=Step.ORDER)
    c.on_silence()
    c.on_silence()
    caller(c, "hello?")
    assert c.silences == 0


def test_silence_after_cut_off_read_back_reads_it_again() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c, interrupted=True)
    assert spell("AB12CD34") in c.on_silence()
    assert c.read_back_due == "AB12CD34"


# --- no value: re-ask twice, then offer a rep ----------------------------------------


def test_no_value_reasks_with_growing_hints_then_offers_rep() -> None:
    c = OrderCapture(step=Step.ORDER)
    hints = []
    for i in range(MAX_UNCLEAR_REASKS):
        caller(c, "blorp fizzle")
        out = facts(c.report_no_value())
        assert out["result"] == "ask_again" and out["attempt"] == i + 1
        hints.append(out["hint"])
    assert "confirmation email" in hints[0] and "example" in hints[1]
    caller(c, "what's the weather?")
    assert facts(c.report_no_value())["result"] == "offer_rep"
    assert c.step is Step.OFFER_REP and c.offer_from is Step.ORDER


def test_accept_rep_hands_off() -> None:
    c = OrderCapture(step=Step.OFFER_REP, offer_from=Step.ORDER, offer_reason="test")
    assert facts(c.accept_rep())["result"] == "handing_off"
    assert c.end is End.HANDOFF and "accepted" in c.handoff_reason


def test_decline_rep_starts_over_with_fresh_counts() -> None:
    c = OrderCapture(step=Step.ORDER)
    for _ in range(MAX_UNCLEAR_REASKS + 1):
        caller(c, "blorp")
        c.report_no_value()
    assert facts(c.decline_rep())["result"] == "keep_trying"
    assert c.step is Step.ORDER and c.unclear == 0


def _decline_offers(c: OrderCapture) -> None:
    """Plays MAX_REP_OFFERS rounds of: run out of unclear tries, offer, decline."""
    for _ in range(MAX_REP_OFFERS):
        for _ in range(MAX_UNCLEAR_REASKS + 1):
            caller(c, "blorp")
            c.report_no_value()
        assert c.step is Step.OFFER_REP
        caller(c, "no")
        assert facts(c.decline_rep())["result"] == "keep_trying"


def test_declined_rep_then_limit_again_ends_call_instead_of_looping() -> None:
    """The live call that looped: 3 misses, offer, no, 3 misses, offer, no, ..."""
    c = OrderCapture(step=Step.ORDER)
    _decline_offers(c)
    for _ in range(MAX_UNCLEAR_REASKS):
        caller(c, "blorp")
        assert facts(c.report_no_value())["result"] == "ask_again"
    caller(c, "blorp")
    out = facts(c.report_no_value())
    assert out["result"] == "ending_call" and "goodbye" in out["instruction"]
    assert c.step is Step.ENDED and c.end is End.GAVE_UP and c.final_words_due
    assert c.rep_offers == MAX_REP_OFFERS


def test_declined_rep_then_silence_ends_call() -> None:
    c = OrderCapture(step=Step.ORDER)
    _decline_offers(c)
    for _ in range(MAX_SILENCE_REASKS):
        c.on_silence()
    assert "ending_call" in c.on_silence()
    assert c.end is End.GAVE_UP


def test_value_instead_of_answering_offer_continues() -> None:
    c = OrderCapture(step=Step.OFFER_REP, offer_from=Step.ORDER)
    out = record_order(c, "oh wait, it's A B 1 2 C D 3 4", "AB12CD34")
    assert out["result"] == "read_back" and c.step is Step.CONFIRM_ORDER


def test_stale_offer_does_not_unlock_the_wrong_value() -> None:
    c = OrderCapture(step=Step.ORDER, offer_from=Step.ZIP)
    caller(c, "9 4 1 0 7")
    assert "error" in facts(c.record_zip("94107"))


# --- heard but wrong format: re-ask three times, then hand off ------------------------


def test_invalid_order_reasks_three_times_then_hands_off() -> None:
    c = OrderCapture(step=Step.ORDER)
    hints = []
    for i in range(MAX_INVALID_REASKS):
        out = record_order(c, "A B 1 2 C D 3", "AB12CD3")
        assert out["result"] == "wrong_format" and out["attempt"] == i + 1
        assert out["heard_spelled"] == spell("AB12CD3")
        hints.append(out.get("hint", ""))
    assert hints[0] == "" and "bravo" in hints[1] and "slowly" in hints[2]
    assert record_order(c, "A B 1 2 C D 3", "AB12CD3")["result"] == "handing_off"
    assert c.end is End.HANDOFF and "validation" in c.handoff_reason


def test_invalid_zip_reasks_three_times_then_hands_off() -> None:
    c = OrderCapture(step=Step.ZIP, order_number="AB12CD34")
    for _ in range(MAX_INVALID_REASKS):
        caller(c, "9 4 1 0")
        assert facts(c.record_zip("9410"))["result"] == "wrong_format"
    caller(c, "9 4 1 0")
    assert facts(c.record_zip("9410"))["result"] == "handing_off"


def test_counters_are_separate() -> None:
    c = OrderCapture(step=Step.ORDER)
    caller(c, "blorp")
    c.report_no_value()  # unclear 1
    record_order(c, "A B 1", "AB1")  # invalid 1
    caller(c, "blorp")
    c.report_no_value()  # unclear 2
    c.on_silence()  # silence 1
    assert (c.unclear, c.invalid, c.silences) == (2, 1, 1) and c.step is Step.ORDER


# --- valid but lookup fails: retry twice, then hand off -------------------------------


async def _attempt(c: OrderCapture, zip_code: str) -> dict:
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c)
    caller(c, "yes")
    c.confirm_order()
    caller(c, " ".join(zip_code))
    c.record_zip(zip_code)
    hear_read_back(c)
    caller(c, "yes")
    c.confirm_zip()
    return facts(await c.lookup())


async def test_lookup_fails_then_hands_off() -> None:
    c = OrderCapture(step=Step.ORDER)
    for i in range(MAX_LOOKUP_RETRIES):
        out = await _attempt(c, "10001")
        assert out["result"] == "order_not_found" and out["attempt"] == i + 1
        assert c.step is Step.ORDER
    assert (await _attempt(c, "10001"))["result"] == "handing_off"
    failures = MAX_LOOKUP_RETRIES + 1
    assert c.end is End.HANDOFF
    assert f"lookup failed {failures} times" in c.handoff_reason


async def test_lookup_succeeds_after_a_failure() -> None:
    c = OrderCapture(step=Step.ORDER)
    await _attempt(c, "10001")
    assert (await _attempt(c, "94107"))["result"] == "order_found"


# --- other ----------------------------------------------------------------------------


def test_tools_refuse_at_the_wrong_step() -> None:
    c = OrderCapture(step=Step.ORDER)
    assert "error" in facts(c.confirm_order())
    assert "error" in facts(c.accept_rep())
    assert "error" in facts(c.decline_rep())


def test_request_rep_works_at_any_open_step() -> None:
    for step in (Step.ORDER, Step.CONFIRM_ORDER, Step.ZIP, Step.DONE):
        c = OrderCapture(step=step)
        assert facts(c.request_rep())["result"] == "handing_off"
        assert c.end is End.HANDOFF
    assert "error" in facts(OrderCapture(step=Step.ENDED).request_rep())


def test_tools_offered_per_step() -> None:
    assert "record_order_number" in OrderCapture(step=Step.ORDER).tools_for_step()
    assert "confirm_order_number" not in OrderCapture(step=Step.ORDER).tools_for_step()
    assert OrderCapture(step=Step.ENDED).tools_for_step() == set()
    offer = OrderCapture(step=Step.OFFER_REP, offer_from=Step.ZIP).tools_for_step()
    assert "record_zip_code" in offer and "record_order_number" not in offer


def test_yes_and_zip_in_the_same_turn() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c)
    caller(c, "Yes that's right, and my zip code is 1 0 0 0 1")
    out = facts(c.confirm_order(zip_code="10001"))
    assert out["result"] == "order_number_saved" and out["read_back"] == spell("10001")
    assert c.order_number == "AB12CD34" and c.step is Step.CONFIRM_ZIP


def test_zip_said_after_the_step_changes_is_still_checked_against_that_turn() -> None:
    c = OrderCapture(step=Step.ORDER)
    record_order(c, "A B 1 2 C D 3 4", "AB12CD34")
    hear_read_back(c)
    caller(c, "Yes, and the zip is 1 0 0 0 1")
    c.confirm_order()  # model left the zip for a separate call
    assert facts(c.record_zip("10001"))["result"] == "read_back"


def test_going_back_to_change_the_order_number() -> None:
    c = OrderCapture(order_number="AB12CD34", step=Step.ZIP)
    caller(c, "wait, it should be X K 9 M 2 P 7 Q")
    assert facts(c.change_order("XK9M2P7Q"))["read_back"] == spell("XK9M2P7Q")
    assert c.order_number is None and c.step is Step.CONFIRM_ORDER


def test_going_back_without_the_new_number_asks_for_it() -> None:
    c = OrderCapture(order_number="AB12CD34", step=Step.CONFIRM_ZIP)
    caller(c, "hold on, my order number is wrong")
    assert facts(c.change_order())["result"] == "going_back"
    assert c.order_number is None and c.step is Step.ORDER


def test_a_zip_sent_as_a_new_order_number_keeps_the_confirmed_one() -> None:
    c = OrderCapture(order_number="AB12CD34", step=Step.ZIP)
    caller(c, "9 4 1 0 7")
    assert "error" in facts(c.change_order("94107"))
    assert c.order_number == "AB12CD34" and c.step is Step.ZIP and c.invalid == 0
    assert "error" in facts(
        OrderCapture(step=Step.ORDER).change_order("XK9M2P7Q")
    )  # wrong step


def test_code_ending_the_call_allows_one_final_reply() -> None:
    c = OrderCapture(step=Step.ORDER)
    c.request_rep()
    assert c.final_words_due and c.step is Step.ENDED
    c = OrderCapture(step=Step.DONE, idle_check_ins=2)
    c.on_silence()
    assert c.end is End.SILENCE and c.final_words_due


# --- the opening question and off-topic requests ---------------------------------------


def test_call_starts_at_the_opening_question() -> None:
    c = OrderCapture()
    assert c.step is Step.MENU
    assert c.must_use_a_tool()
    assert {
        "start_order_status",
        "report_off_topic",
        "report_no_request",
        "request_rep",
        "end_call",
    } == c.tools_for_step()


def test_order_status_request_asks_for_the_order_number() -> None:
    c = OrderCapture()
    caller(c, "I want to check on my order")
    assert facts(c.start_order_status())["result"] == "order_status"
    assert c.step is Step.ORDER


def test_order_number_given_with_the_request_is_read_back() -> None:
    c = OrderCapture()
    caller(c, "Where is my order? It's A B 1 2 C D 3 4")
    f = facts(c.start_order_status("AB12CD34"))
    assert f["read_back"] == spell("AB12CD34")
    assert c.step is Step.CONFIRM_ORDER


def test_invented_order_number_with_the_request_is_refused() -> None:
    c = OrderCapture()
    caller(c, "I want my order status")
    c.start_order_status("AB12CD34")
    assert c.pending_order is None and c.step is Step.ORDER


def test_off_topic_is_declined_then_ends_the_call() -> None:
    c = OrderCapture()
    for i in range(1, MAX_OFF_TOPIC_REDIRECTS + 1):
        caller(c, "What's the weather today?")
        f = facts(c.report_off_topic())
        assert f["result"] == "out_of_scope" and f["attempt"] == i
        assert c.step is Step.MENU and c.end is None
    caller(c, "Tell me a joke")
    assert facts(c.report_off_topic())["result"] == "ending_call"
    assert c.step is Step.ENDED and c.end is End.OFF_TOPIC and c.final_words_due


def test_off_topic_counts_across_the_whole_call() -> None:
    c = OrderCapture()
    caller(c, "What's your return policy?")
    c.report_off_topic()
    caller(c, "Okay, check my order")
    c.start_order_status()
    assert c.off_topic == 1  # not reset by moving on


def test_another_order_after_a_lookup_starts_fresh() -> None:
    c = OrderCapture(step=Step.DONE, order_number="AB12CD34", zip_code="94107")
    caller(c, "Can you check another order?")
    c.start_order_status()
    assert c.step is Step.ORDER
    assert c.order_number is None and c.zip_code is None


def test_menu_tools_are_refused_mid_collection() -> None:
    c = OrderCapture(step=Step.ORDER)
    assert "error" in facts(c.report_off_topic())
    assert "error" in facts(c.start_order_status())


def test_greetings_are_not_off_topic_but_are_capped() -> None:
    c = OrderCapture()
    for i in range(1, MAX_UNCLEAR_REASKS + 1):
        caller(c, "Hello?")
        f = facts(c.report_no_request())
        assert f["result"] == "no_request" and f["attempt"] == i
        assert c.off_topic == 0 and c.step is Step.MENU
    caller(c, "Hello?")
    assert facts(c.report_no_request())["result"] == "ending_call"
    assert c.step is Step.ENDED and c.end is End.GAVE_UP
