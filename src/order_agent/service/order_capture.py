"""Call state for the order-status agent: the facts, the rules, the effects.

The model interprets the caller and words every reply. This module owns:

- checking the values the model reports: the format (8 letters/digits, 5 digits),
  and that those characters were actually in the caller's words,
- the steps, retry counters and limits, and when to offer or hand off to a rep,
- what the agent may talk about: anything but order status is declined, counted,
  and ends the call after MAX_OFF_TOPIC_REDIRECTS,
- read-back receipts: a "yes" counts only if the read-back was spoken in full and
  the yes came in a later caller message,
- saving confirmed values and the lookup.

Methods return facts as JSON for the model to phrase, never sentences to speak.
"""

import json
from dataclasses import dataclass, field

from order_agent.api.orders_api import search_order
from order_agent.models.call import End, Step
from order_agent.utils.constants import (
    MAX_IDLE_CHECK_INS,
    MAX_INVALID_REASKS,
    MAX_LOOKUP_RETRIES,
    MAX_OFF_TOPIC_REDIRECTS,
    MAX_REP_OFFERS,
    MAX_SILENCE_REASKS,
    MAX_UNCLEAR_REASKS,
    ORDER_LEN,
    ZIP_LEN,
)
from order_agent.utils.spelling import (
    clean_characters,
    contains_read_back,
    spell,
    was_said,
)

NAME = {Step.ORDER: "order number", Step.ZIP: "zip code"}
CONFIRM = {Step.ORDER: Step.CONFIRM_ORDER, Step.ZIP: Step.CONFIRM_ZIP}
EXPECTED = {
    Step.ORDER: f"exactly {ORDER_LEN} letters and numbers",
    Step.ZIP: f"exactly {ZIP_LEN} digits",
}

# What the next reply should focus on, per attempt (the last one repeats). These
# are hints for the model, not words to say.
UNCLEAR_HINTS = {
    Step.ORDER: [
        "mention it's on their confirmation email, eight letters and numbers",
        "give a short example of how to say it, like A, B, one, two",
    ],
    Step.ZIP: ["", "suggest saying the digits one at a time"],
}
INVALID_HINTS = {
    Step.ORDER: [
        "",
        "suggest saying letters with words, like B as in bravo",
        "suggest going slowly, one character at a time",
    ],
    Step.ZIP: ["", "suggest saying each digit separately", "suggest going slowly"],
}

# Tools the model may use at each step; request_rep and end_call are added while
# the call is open. Keeping the rest out of the request keeps it focused.
STEP_TOOLS = {
    Step.MENU: {"start_order_status", "report_off_topic", "report_no_request"},
    Step.ORDER: {"record_order_number", "report_no_value"},
    Step.CONFIRM_ORDER: {
        "confirm_order_number",
        "reject_order_number",
        "correct_character",
        "record_order_number",
    },
    Step.ZIP: {"record_zip_code", "report_no_value", "change_order_number"},
    Step.CONFIRM_ZIP: {
        "confirm_zip_code",
        "reject_zip_code",
        "correct_character",
        "record_zip_code",
        "change_order_number",
    },
    Step.OFFER_REP: {"accept_rep", "decline_rep"},
    Step.DONE: {"start_order_status", "report_off_topic"},
    Step.ENDED: set(),
}


def _valid(step: Step, value: str) -> bool:
    """Format check: an order number has exactly ORDER_LEN letters or digits, a zip
    code exactly ZIP_LEN digits. Values are already cleaned (uppercase, no
    punctuation) when this runs.

    Args:
        step: which value is meant: Step.ORDER for the order number,
            Step.ZIP for the zip code.
        value: the cleaned value the caller said (uppercase letters and
            digits only).
    """
    if step is Step.ORDER:
        return len(value) == ORDER_LEN
    return len(value) == ZIP_LEN and value.isdigit()


def _hint(table: dict[Step, list[str]], step: Step, attempt: int) -> str:
    """Picks the hint for this attempt from a list that grows more helpful (attempt
    1 gets the first entry). Once the list runs out, the last hint repeats.

    Args:
        table: the hint lists to pick from: UNCLEAR_HINTS (nothing usable
            heard) or INVALID_HINTS (heard, wrong format), keyed by step.
        step: which value is meant: Step.ORDER for the order number,
            Step.ZIP for the zip code.
        attempt: how many misses of this kind so far, starting at 1.
    """
    options = table[step]
    return options[min(attempt, len(options)) - 1]


def _facts(**facts: object) -> str:
    """Encodes facts for the model as a JSON string, leaving out empty values so
    the model only sees what applies.

    Args:
        **facts: the facts to send, by name. Keys the model sees: result
            (what happened, e.g. read_back, ask_again, wrong_format,
            offer_rep, handing_off, order_found), read_back (the exact words
            to say when reading a value back, e.g. "A as in alpha, B as in
            bravo, one, two"), heard_spelled (what was heard, spelled out),
            hint (what the next reply should focus on), instruction or next
            (what the reply should do), note (extra context), attempt and
            attempts_allowed (where the caller is in the retry limit),
            reason, error, and the order's item, status and
            expected_or_delivered_on.
    """
    return json.dumps({k: v for k, v in facts.items() if v not in ("", None)})


# --- the call -----------------------------------------------------------------------


@dataclass
class OrderCapture:
    """Everything one call knows and decides, outside the model. One instance per
    call, shared by the agent and every tool (through session.userdata)."""

    # Where the call is: the opening "how can I help", which value is being asked
    # for or confirmed, a rep offer, done, or ending. Decides which tools the model
    # gets and its step note.
    step: Step = Step.MENU

    # Values the caller said that passed the checks and were read back, waiting
    # for their yes. Cleaned form, e.g. "AB12CD34" and "94107".
    pending_order: str | None = None
    pending_zip: str | None = None
    # Values the caller confirmed after hearing the full read-back. Only these
    # are used for the lookup.
    order_number: str | None = None
    zip_code: str | None = None

    # Misses for the value currently being asked for. Reset when that value is
    # read back, or when asking starts afresh.
    silences: int = 0  # check-ins because the caller was silent
    unclear: int = 0  # turns with no usable value (gibberish, questions, off-topic)
    invalid: int = 0  # values heard clearly but in the wrong format
    lookup_failures: int = 0  # confirmed values that matched no order (whole call)
    idle_check_ins: int = 0  # check-ins for silence at steps with no value pending
    # Requests about anything but order status (whole call, never reset). Each is
    # declined; once it passes MAX_OFF_TOPIC_REDIRECTS the call ends politely.
    off_topic: int = 0

    # The open rep offer: which value was being asked for when it was made (asked
    # for again if the caller declines), and why it was made.
    offer_from: Step | None = None
    offer_reason: str = ""
    # Rep offers made so far in this call (whole call, never reset). Once it
    # reaches MAX_REP_OFFERS, reaching a limit again ends the call politely.
    rep_offers: int = 0
    # How the call ends once the final words have been spoken: a handoff to a rep,
    # or hanging up after silence. None while the call goes on.
    end: End | None = None
    # Why the call is handed off, e.g. "order lookup failed 2 times"; written to
    # the handoff record.
    handoff_reason: str = ""
    # True right after code ended the call: the model may speak exactly one more
    # reply (the goodbye or "connecting you to a representative").
    final_words_due: bool = False

    # Everything the caller said since the current value was first asked for:
    # the evidence a reported value must appear in.
    heard: list[str] = field(default_factory=list)
    # How many caller messages there have been in the whole call. A yes only
    # counts if it comes after the read-back's receipt in this count.
    caller_turns: int = 0
    # The value that must be read back next, e.g. "AB12CD34". The agent's next
    # reply has to contain spell(read_back_due), such as "A as in alpha, B as in
    # bravo, one, two, ...", word for word; it stays due until a reply containing
    # it has played in full.
    read_back_due: str | None = None
    # Proof the caller heard a read-back in full: the value, and caller_turns at
    # the moment it finished playing.
    receipt: tuple[str, int] | None = None
    # Each caller message with the step it came in at, e.g. "order: 'A B 1 2'";
    # saved with a handoff so a person can see what happened.
    log: list[str] = field(default_factory=list)

    # --- events -------------------------------------------------------------------

    def on_caller_message(self, text: str) -> None:
        """Records a new caller message: counts it (a read-back approval must
        come in a later message), keeps its text as evidence that reported
        values were really said, resets the silence counters because the
        caller is talking, and logs it with the current step for the handoff
        record.

        Args:
            text: what the caller said, as transcribed by speech-to-text
                (for example "a b one two c d three four").
        """
        self.caller_turns += 1
        self.heard.append(text)
        self.silences = self.idle_check_ins = 0
        self.log.append(f"{self.step.value}: {text!r}")

    def on_agent_message(self, text: str, interrupted: bool) -> None:
        """Called when an agent reply has finished. If a read-back is due and
        this reply played in full (not interrupted) and contained the exact
        spelling, stores a receipt: the value and the caller-message count
        at that moment. A "yes" counts only if it comes in a later caller
        message.

        Args:
            text: what the agent said in this reply, with expressive
                tags still in it.
            interrupted: True if the caller started talking before the
                reply finished playing, so not all of it was heard.
        """
        due = self.read_back_due
        if due and not interrupted and contains_read_back(text, due):
            self.receipt = (due, self.caller_turns)
            self.read_back_due = None

    # --- what the model may use and must know ---------------------------------------

    def tools_for_step(self) -> set[str]:
        """Names of the tools the model may use right now. Each step has its
        own set (STEP_TOOLS). While a rep is offered, the caller may also
        just give the value being asked for. request_rep and end_call are
        allowed at every step until the call has ended, when nothing is.
        """
        tools = set(STEP_TOOLS[self.step])
        if self.step is Step.ENDED:
            return tools
        if self.step is Step.OFFER_REP and self.offer_from is Step.ORDER:
            tools.add("record_order_number")  # caller gives a value instead of yes/no
        if self.step is Step.OFFER_REP and self.offer_from is Step.ZIP:
            tools.add("record_zip_code")
        return tools | {"request_rep", "end_call"}

    def must_use_a_tool(self) -> bool:
        """True at the opening question and at the order-number and zip-code
        steps. There, every caller turn must be classified by the model with a
        tool call (order status, off-topic, a value, no value, a rep request,
        or hanging up) so code can count it; a plain text reply would skip the
        counting and could answer an off-topic question.
        """
        return self.step in (Step.MENU, Step.ORDER, Step.ZIP)

    # --- what the caller wants -----------------------------------------------------------

    def start_order_status(self, characters: str = "", zip_code: str = "") -> str:
        """The model decided the caller wants an order status: at the opening
        question, or after an order was found (another order). Starts asking
        for the order number. If the caller already said it in this turn, it
        goes straight through record_order (checked and read back).

        Args:
            characters: the order number, if the caller said it in the same
                turn as asking for a status, e.g. "AB12CD34"; or empty.
            zip_code: a zip code said in the same turn, or empty.
        """
        if self.step not in (Step.MENU, Step.DONE):
            return self._wrong_step("the opening question or a finished lookup")
        if self.step is Step.DONE:  # another order: forget the previous one
            self.order_number = self.pending_order = None
            self.zip_code = self.pending_zip = None
        self._start(Step.ORDER)
        if characters:
            return self.record_order(characters, zip_code)
        return _facts(
            result="order_status",
            next=f"ask for the {ORDER_LEN}-character order number, one character at a "
            "time",
        )

    def report_no_request(self) -> str:
        """The model decided the caller's turn at the opening question said
        nothing about what they need: a greeting, "hello?", filler or noise.
        Not off-topic, so it doesn't use up an off-topic attempt. Counted as
        unclear; within MAX_UNCLEAR_REASKS the model invites them to say
        what they need, after that the call ends politely.
        """
        if self.step is not Step.MENU:
            return self._wrong_step("the opening question")
        self.unclear += 1
        if self.unclear > MAX_UNCLEAR_REASKS:
            self.step, self.end = Step.ENDED, End.GAVE_UP
            self.final_words_due = True
            return _facts(
                result="ending_call",
                reason=f"no request heard {self.unclear} times",
                instruction="Say you couldn't understand how you can help, suggest "
                "they call back, thank them for calling and say goodbye. Don't ask "
                "anything.",
            )
        return _facts(
            result="no_request",
            attempt=self.unclear,
            attempts_allowed=MAX_UNCLEAR_REASKS,
            next="briefly ask how you can help; you can check the status of an order",
        )

    def report_off_topic(self) -> str:
        """The model decided the caller asked about something other than order
        status. Counts it for the whole call. Within MAX_OFF_TOPIC_REDIRECTS,
        tells the model to decline without giving any information on the
        topic and to steer back; after that, ends the call politely.
        """
        if self.step not in (Step.MENU, Step.DONE):
            return self._wrong_step("the opening question or a finished lookup")
        self.off_topic += 1
        if self.off_topic > MAX_OFF_TOPIC_REDIRECTS:
            self.step, self.end = Step.ENDED, End.OFF_TOPIC
            self.final_words_due = True
            return _facts(
                result="ending_call",
                reason=f"off-topic requests {self.off_topic} times",
                instruction="Say that this line can only help with order status, "
                "thank the caller for calling and say goodbye. Don't answer what they "
                "asked and don't ask anything.",
            )
        next_ = (
            "ask whether they would like to check the status of an order"
            if self.step is Step.MENU
            else "ask if there's anything else about their order"
        )
        return _facts(
            result="out_of_scope",
            attempt=self.off_topic,
            attempts_allowed=MAX_OFF_TOPIC_REDIRECTS,
            instruction="Say in one sentence that you can only help with checking an "
            "order's status. Don't answer, comment on, or give any information about "
            "what they asked, even partly.",
            next=next_,
        )

    # --- reported values (the model's interpretation, checked here) ---------------------

    def record_order(self, characters: str, zip_code: str = "") -> str:
        """The model reports the order number it heard. _check verifies the
        step, that the characters were actually said, and the format; a miss
        is counted and returned as facts. A valid number is held for
        confirmation and read back. A zip code said in the same turn is kept
        for later if it passes its own checks; otherwise the model is told
        to ask for it later.

        Args:
            characters: the order number as the model understood it,
                e.g. "AB12CD34"; may be the wrong length, which is
                checked here.
            zip_code: a zip code the caller said in the same turn, or
                empty.
        """
        value, problem = self._check(Step.ORDER, characters)
        if problem:
            return problem
        note = ""
        z = clean_characters(zip_code)
        if z:
            if _valid(Step.ZIP, z) and was_said(z, " ".join(self.heard)):
                self.pending_zip = z
            else:
                note = "The zip code they mentioned wasn't clear; ask for it later."
        return self._read_back(Step.ORDER, value, note=note)

    def record_zip(self, characters: str) -> str:
        """The model reports the zip code it heard. Same checks as the order
        number (step, digits actually said, exactly 5 digits). A valid zip
        code is held for confirmation and read back; otherwise the counted
        miss is returned as facts.

        Args:
            characters: the zip code as the model understood it, e.g.
                "94107"; may be the wrong length or contain letters,
                which is checked here.
        """
        value, problem = self._check(Step.ZIP, characters)
        return problem or self._read_back(Step.ZIP, value)

    def change_order(self, characters: str = "") -> str:
        """At the zip-code steps, the model decided the caller wants to change
        the confirmed order number. With no new number, goes back to asking
        for it. A new number must have the right format and be in the
        caller's latest message; only then is the confirmed number replaced
        and the new one read back. Otherwise the confirmed number is kept
        and the model asks again, so a zip code sent here by mistake can't
        wipe it.

        Args:
            characters: the new order number if the caller said it in
                this turn, e.g. "XK9M2P7Q"; empty when they only said
                the old one is wrong.
        """
        if self.step not in (Step.ZIP, Step.CONFIRM_ZIP):
            return self._wrong_step("the zip code step")
        value = clean_characters(characters)
        if not value:
            self._back_to_order()
            return _facts(result="going_back", next="ask for the new order number")
        said = self.heard[-1] if self.heard else ""
        if not (_valid(Step.ORDER, value) and was_said(value, said)):
            return _facts(
                error=f"'{value}' isn't a clear {ORDER_LEN}-character order number from "
                "the caller's words. Ask them to say the new order number."
            )
        self._back_to_order()
        return self.record_order(value)

    def _check(self, step: Step, characters: str) -> tuple[str, str]:
        """Shared checks for a reported value. Refuses it at the wrong step
        (except while a rep is offered for that value, which goes back to
        asking). Then: nothing given is an error; characters the caller
        never said count as an unclear turn (only an error while
        confirming); a wrong format counts as invalid. Returns (value, "")
        when the value can be read back, or ("", facts) to reply with.

        Args:
            step: which value is meant: Step.ORDER for the order number,
                Step.ZIP for the zip code.
            characters: the value as the model reported it, before
                cleaning.
        """
        offered = self.step is Step.OFFER_REP and self.offer_from is step
        if self.step not in (step, CONFIRM[step]) and not offered:
            return "", self._wrong_step(f"asking for the {NAME[step]}")
        if offered:
            self.step = step
        value = clean_characters(characters)
        if not value:
            return "", _facts(error="No characters given. Use report_no_value instead.")
        if not was_said(value, " ".join(self.heard)):
            note = f"'{value}' is not in what the caller said. Don't guess; ask again."
            if self.step is CONFIRM[step]:
                return "", _facts(error=note)
            return "", self.report_no_value(note=note)
        if not _valid(step, value):
            return "", self._invalid(step, value)
        return value, ""

    def report_no_value(self, note: str = "") -> str:
        """The model decided the caller's turn had no value in it (a question,
        noise, or something unrelated). Counts an unclear turn for the value
        being asked for. Within MAX_UNCLEAR_REASKS, returns facts to answer
        any question and ask again with a growing hint; after that, offers a
        rep. While a rep is offered, it counts against the value the offer
        came from.

        Args:
            note: extra context for the model, e.g. that the characters
                it reported weren't in what the caller said; empty when
                the model itself found no value.
        """
        step = self.step if self.step in (Step.ORDER, Step.ZIP) else self.offer_from
        if step not in (Step.ORDER, Step.ZIP):
            return self._wrong_step("asking for a value")
        self.step = step
        self.unclear += 1
        if self.unclear > MAX_UNCLEAR_REASKS:
            return self._offer_rep(
                step, f"{NAME[step]} not understood {self.unclear} times"
            )
        return _facts(
            result="ask_again",
            value=NAME[step],
            attempt=self.unclear,
            attempts_allowed=MAX_UNCLEAR_REASKS,
            hint=_hint(UNCLEAR_HINTS, step, self.unclear),
            note=note,
            instruction=f"Answer any question the caller asked in one short sentence, "
            f"then ask again for the {NAME[step]}. Don't apologise if you understood them.",
        )

    def _invalid(self, step: Step, value: str) -> str:
        """Counts a value heard clearly but in the wrong format (wrong length,
        or letters in a zip code). Within MAX_INVALID_REASKS, returns facts
        telling the caller what was heard and the expected format, with a
        growing hint; after that, hands off to a rep without offering.

        Args:
            step: which value is meant: Step.ORDER for the order number,
                Step.ZIP for the zip code.
            value: the cleaned value that failed the format check, e.g.
                "AB12CD3" (7 characters).
        """
        self.invalid += 1
        if self.invalid > MAX_INVALID_REASKS:
            return self._handoff(f"{NAME[step]} failed validation {self.invalid} times")
        if step is Step.ORDER:
            heard = f"{len(value)} characters"
        else:
            heard = f"{len(value)} digits" if value.isdigit() else "letters in it"
        return _facts(
            result="wrong_format",
            value=NAME[step],
            heard_spelled=spell(value),
            heard=heard,
            expected=EXPECTED[step],
            attempt=self.invalid,
            attempts_allowed=MAX_INVALID_REASKS,
            hint=_hint(INVALID_HINTS, step, self.invalid),
            instruction=f"Tell the caller what you heard (heard_spelled) and that a "
            f"{NAME[step]} has {EXPECTED[step]}, then ask again.",
        )

    def _read_back(
        self, step: Step, value: str, result: str = "read_back", note: str = ""
    ) -> str:
        """Holds `value` for confirmation: stores it as pending, moves to the
        confirm step, resets the attempt counters, and marks a read-back as
        due (voiding any earlier receipt). Returns facts with the exact
        read-back text, which llm_node then makes sure the reply contains.

        Args:
            step: which value is meant: Step.ORDER for the order number,
                Step.ZIP for the zip code.
            value: the cleaned value to confirm, e.g. "AB12CD34". The
                words actually spoken come from spell(value).
            result: the result name the model sees; "order_number_saved"
                when a confirmed order number leads straight into
                reading back a zip code heard earlier.
            note: extra context for the model, e.g. that a zip code
                mentioned alongside wasn't clear.
        """
        if step is Step.ORDER:
            self.pending_order = value
        else:
            self.pending_zip = value
        self.step = CONFIRM[step]
        self._reset_attempts()
        self.read_back_due, self.receipt = value, None
        return _facts(
            result=result,
            value=NAME[step],
            read_back=spell(value),
            note=note,
            instruction="Read the value back to the caller exactly as written in "
            "read_back, then ask if it's correct.",
        )

    # --- the caller's answer to a read-back (decided by the model, checked here) ----------

    def _not_approved(self, value: str | None) -> str:
        """Checks a "yes" against the read-back receipt. It doesn't count if
        nothing is pending, if the read-back of this exact value wasn't
        heard in full (it is then read again), or if the yes came in the
        same caller message as the read-back. Returns facts asking for the
        read-back again, or "" when the yes counts.

        Args:
            value: the value waiting for the caller's yes (pending_order
                or pending_zip); None if nothing is waiting.
        """
        if value is None:
            why = "nothing is waiting for confirmation"
        elif self.receipt is None or self.receipt[0] != value:
            self.read_back_due = value
            why = "the read-back wasn't heard in full"
        elif self.caller_turns <= self.receipt[1]:
            why = "the caller hasn't answered the read-back yet"
        else:
            return ""
        return _facts(
            result="not_confirmed",
            reason=why,
            read_back=spell(value) if value else "",
            instruction="Read the value back exactly as written in read_back and ask "
            "if it's correct.",
        )

    def confirm_order(self, zip_code: str = "") -> str:
        """The model decided the caller agreed with the order-number read-back.
        If the yes counts (_not_approved), saves the order number and moves
        on to the zip code: a zip already heard (earlier, or said in this
        same turn) is read back straight away; otherwise the caller is asked
        for it.

        Args:
            zip_code: a zip code the caller said in the same turn as
                their yes ("yes, and the zip is 1 0 0 0 1"), or empty.
        """
        if self.step is not Step.CONFIRM_ORDER:
            return self._wrong_step("an order number read back")
        problem = self._not_approved(self.pending_order)
        if problem:
            return problem
        self.order_number, self.pending_order = self.pending_order, None
        z = clean_characters(zip_code)
        if _valid(Step.ZIP, z) and was_said(z, self.heard[-1]):
            self.pending_zip = z
        if self.pending_zip:  # said earlier, with the order number
            return self._read_back(
                Step.ZIP, self.pending_zip, result="order_number_saved"
            )
        self._start(Step.ZIP)
        return _facts(
            result="order_number_saved",
            next="briefly thank the caller and ask for the five-digit zip code on the "
            "order",
        )

    def confirm_zip(self) -> str:
        """The model decided the caller agreed with the zip-code read-back. If
        the yes counts, saves the zip code; the confirm_zip_code tool then
        runs the lookup in the same turn.
        """
        if self.step is not Step.CONFIRM_ZIP:
            return self._wrong_step("a zip code read back")
        problem = self._not_approved(self.pending_zip)
        if problem:
            return problem
        self.zip_code, self.pending_zip = self.pending_zip, None
        return _facts(result="zip_code_saved")

    def reject_order(self) -> str:
        """The caller said the order-number read-back is wrong without giving
        the fix. Discards the pending number and starts asking again with
        fresh counters.
        """
        if self.step is not Step.CONFIRM_ORDER:
            return self._wrong_step("an order number read back")
        self.pending_order = None
        self._start(Step.ORDER)
        return _facts(result="discarded", next="ask for the order number again")

    def reject_zip(self) -> str:
        """The caller said the zip-code read-back is wrong without giving the
        fix. Discards the pending zip code and starts asking again with
        fresh counters.
        """
        if self.step is not Step.CONFIRM_ZIP:
            return self._wrong_step("a zip code read back")
        self.pending_zip = None
        self._start(Step.ZIP)
        return _facts(result="discarded", next="ask for the zip code again")

    def correct_character(self, field_name: str, position: int, character: str) -> str:
        """The caller fixed one character of the value being confirmed ("the
        fourth one is M"). The model supplies the position and the
        character; code checks the step, that it is one valid character (a
        digit for a zip code), that the caller actually said it, and that
        the position exists. The corrected value is then read back in full,
        and needs a new yes.

        Args:
            field_name: which value is being corrected: "order" or
                "zip".
            position: the 1-based position the caller named, e.g. 4 for
                "the fourth character".
            character: what that position should be, as one plain letter
                or digit, e.g. "M".
        """
        step = {"order": Step.ORDER, "zip": Step.ZIP}.get(field_name)
        if step is None or self.step is not CONFIRM[step]:
            return self._wrong_step(f"a {field_name} read back")
        value = (self.pending_order if step is Step.ORDER else self.pending_zip) or ""
        char = clean_characters(character)
        if len(char) != 1 or (step is Step.ZIP and not char.isdigit()):
            return _facts(error=f"{character!r} is not one valid character; ask which.")
        if not was_said(char, self.heard[-1] if self.heard else ""):
            return _facts(error=f"The caller didn't say {char!r}; ask which character.")
        if not 1 <= position <= len(value):
            return _facts(
                error=f"Position must be 1 to {len(value)}; ask which position."
            )
        return self._read_back(step, value[: position - 1] + char + value[position:])

    # --- a service rep ----------------------------------------------------------------

    def request_rep(self) -> str:
        """The model decided the caller asked for a person. Allowed at any step
        until the call has ended. Hands off right away, without an apology
        since the caller asked.
        """
        if self.step is Step.ENDED:
            return self._wrong_step("an open call")
        return self._handoff(
            f"caller asked for a person at step {self.step.value}", asked=True
        )

    def accept_rep(self) -> str:
        """The caller accepted the offered rep. Only valid while an offer is
        open; hands off and records why the rep was offered.
        """
        if self.step is not Step.OFFER_REP:
            return self._wrong_step("a service rep offer")
        return self._handoff(
            f"caller accepted rep offer ({self.offer_reason})", asked=True
        )

    def decline_rep(self) -> str:
        """The caller turned the offered rep down. Goes back to asking for the
        value the offer came from, with the attempt counters reset, so the
        caller gets the full number of tries again. The offer itself still
        counts (rep_offers), so if they run out of tries again the call ends
        instead of looping through the offer forever.
        """
        if self.step is not Step.OFFER_REP or self.offer_from is None:
            return self._wrong_step("a service rep offer")
        step = self.offer_from
        self._start(step)
        return _facts(result="keep_trying", next=f"ask for the {NAME[step]} again")

    # --- silence (called by the session's away timer) -----------------------------------

    def on_silence(self) -> str:
        """Called each time the caller has been silent for the timeout. While a
        value is being asked for, checks in and re-asks up to
        MAX_SILENCE_REASKS times, then offers a rep. Silence after a rep
        offer says goodbye and ends the call. At other steps, checks in up
        to MAX_IDLE_CHECK_INS times (reading a cut-off read-back again)
        before ending the call. Returns instructions for the model's next
        reply, or "" once the call has ended.
        """
        if self.step in (Step.ORDER, Step.ZIP):
            self.silences += 1
            if self.silences > MAX_SILENCE_REASKS:
                facts = self._offer_rep(
                    self.step,
                    f"no answer for the {NAME[self.step]} {self.silences} times",
                )
                return f"The caller has been silent. Facts: {facts}"
            return (
                f"The caller has been silent (check-in {self.silences} of "
                f"{MAX_SILENCE_REASKS}). Ask if they're still there, then ask again for "
                f"the {NAME[self.step]}, using different words from last time."
            )
        if self.step is Step.ENDED:
            return ""
        if self.step is Step.OFFER_REP:
            self.idle_check_ins = MAX_IDLE_CHECK_INS  # no answer to the offer: hang up
        self.idle_check_ins += 1
        if self.idle_check_ins > MAX_IDLE_CHECK_INS:
            self.step, self.end = Step.ENDED, End.SILENCE
            self.final_words_due = True
            return (
                "The caller has been silent for a long time. Say you haven't heard "
                "anything so you'll end the call, thank them for calling and say "
                "goodbye. Don't ask anything."
            )
        pending = {
            Step.CONFIRM_ORDER: self.pending_order,
            Step.CONFIRM_ZIP: self.pending_zip,
        }.get(self.step)
        if pending and (self.receipt is None or self.receipt[0] != pending):
            self.read_back_due = pending  # it was cut off: read it again in full
            return (
                "The caller has been silent. Ask if they're still there and read the "
                f"value back again exactly like this: {spell(pending)}. Ask if it's correct."
            )
        return "The caller has been silent. Ask if they're still there and briefly repeat your last question."

    # --- lookup -------------------------------------------------------------------------

    async def lookup(self) -> str:
        """Looks the order up once both values are confirmed. Found: moves to
        DONE and returns the item, status and date. Not found: counts a
        failure and, within MAX_LOOKUP_RETRIES, goes back to asking for the
        order number (without offering a rep); after that, hands off.
        """
        assert self.order_number and self.zip_code
        order = await search_order(self.order_number, self.zip_code)
        if order is not None:
            self.step = Step.DONE
            return _facts(
                result="order_found",
                item=order.item,
                status=order.status,
                expected_or_delivered_on=order.eta,
                next="tell the caller the status, then ask if there's anything else",
            )
        self.lookup_failures += 1
        if self.lookup_failures > MAX_LOOKUP_RETRIES:
            return self._handoff(f"order lookup failed {self.lookup_failures} times")
        self._back_to_order()
        return _facts(
            result="order_not_found",
            attempt=self.lookup_failures,
            attempts_allowed=MAX_LOOKUP_RETRIES,
            next="say no order matches that order number and zip code, then ask for "
            "the order number again. Don't offer a representative; the system will if "
            "it's needed.",
        )

    # --- helpers ------------------------------------------------------------------------

    def _start(self, step: Step) -> None:
        """Starts asking for a value from scratch: sets the step, clears any
        due read-back and resets the attempt counters. The caller's latest
        message is kept as evidence, since it may already contain the next
        value ("yes, and the zip is 1 0 0 0 1").

        Args:
            step: the collection step to start: Step.ORDER or Step.ZIP.
        """
        self.step = step
        # Keep the current caller message: it may already hold the next value
        # ("yes, and the zip is 1 0 0 0 1").
        self.heard = self.heard[-1:]
        self.read_back_due = None
        self._reset_attempts()

    def _back_to_order(self) -> None:
        """Goes back to asking for the order number: forgets the confirmed or
        pending order number and the confirmed zip code. A zip code heard
        but not yet confirmed is kept, so it can be read back once the new
        order number is confirmed.
        """
        self.order_number = self.pending_order = self.zip_code = None
        self._start(Step.ORDER)

    def _reset_attempts(self) -> None:
        """Sets the silence, unclear, invalid and idle counters back to zero.
        Lookup failures count for the whole call and are not reset.
        """
        self.silences = self.unclear = self.invalid = self.idle_check_ins = 0

    def _offer_rep(self, from_step: Step, reason: str) -> str:
        """Moves to offering a service representative, remembering which value
        was being asked for (to go back to if the caller declines) and why
        (for the handoff record). Returns facts telling the model to make
        the offer.

        Args:
            from_step: the value being asked for when the offer was made
                (Step.ORDER or Step.ZIP); asked for again if the caller
                declines.
            reason: why the rep is offered, e.g. "order number not
                understood 3 times"; kept for the handoff record.

        Once MAX_REP_OFFERS offers have been made (and declined), ends the
        call with a polite goodbye instead of offering again.
        """
        if self.rep_offers >= MAX_REP_OFFERS:
            return self._give_up(reason)
        self.rep_offers += 1
        self.step, self.offer_from, self.offer_reason = (
            Step.OFFER_REP,
            from_step,
            reason,
        )
        return _facts(
            result="offer_rep",
            reason=reason,
            instruction="Offer to connect the caller with a service representative "
            "and ask if they'd like that.",
        )

    def _handoff(self, reason: str, asked: bool = False) -> str:
        """Ends the call with a handoff to a service representative: records
        the reason, marks the call as ending, and allows one final reply.
        The facts tell the model to say it is connecting the caller and to
        ask them to hold, with a short apology first unless the caller asked
        for a person.

        Args:
            reason: why the call is handed off, e.g. "order lookup
                failed 2 times"; written to the handoff record.
            asked: True if the caller asked for a person (no apology
                needed); False if the agent gave up after too many
                failures.
        """
        self.step, self.end, self.handoff_reason = Step.ENDED, End.HANDOFF, reason
        self.final_words_due = True
        tell = (
            "you're connecting them with a service representative now and ask them to "
            "hold. Don't ask anything."
        )
        if asked:
            instruction = f"Tell the caller {tell}"
        else:
            instruction = (
                "Briefly apologise that you couldn't sort it out, then tell the caller "
                + tell
            )
        return _facts(result="handing_off", reason=reason, instruction=instruction)

    def _give_up(self, reason: str) -> str:
        """Ends the call politely after the caller already declined a rep and
        then ran out of tries again: marks the call as ending (no handoff)
        and allows one final reply. The facts tell the model to apologise
        once, suggest calling back with the order confirmation, and say
        goodbye without asking anything.

        Args:
            reason: the limit just reached, e.g. "order number not
                understood 3 times"; logged with the result.
        """
        self.step, self.end = Step.ENDED, End.GAVE_UP
        self.final_words_due = True
        return _facts(
            result="ending_call",
            reason=reason,
            instruction="Briefly apologise that you couldn't find their order, suggest "
            "they call back when they have their order confirmation email, thank them "
            "for calling and say goodbye. Don't ask anything.",
        )

    def _wrong_step(self, what: str) -> str:
        """Error facts for a tool used at the wrong step, such as confirming
        when nothing was read back. Nothing changes; the model just sees why
        and replies accordingly.

        Args:
            what: the step the tool needs, in words, e.g. "an order
                number read back".
        """
        return _facts(
            error=f"Not possible now: the call isn't at {what} (step {self.step.value})."
        )
