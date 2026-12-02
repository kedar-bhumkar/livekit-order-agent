"""The order-status agent: limits which tools the model may use at each step and
checks that read-backs contain the exact value. The model writes every reply."""

import dataclasses
from collections.abc import AsyncIterable

from livekit.agents import (
    Agent,
    ConversationItemAddedEvent,
    ModelSettings,
    inference,
    llm,
)
from livekit.agents.beta.tools import EndCallTool

from order_agent.agent.prompts import (
    END_CALL_INSTRUCTIONS,
    GREETING,
    INSTRUCTIONS,
    STEP_NOTES,
)
from order_agent.logger.log_setup import get_logger
from order_agent.models.call import Step
from order_agent.service.order_capture import OrderCapture
from order_agent.tools import ALL_TOOLS
from order_agent.utils.constants import LLM_MODEL, READ_BACK_RETRIES
from order_agent.utils.spelling import contains_read_back, spell

logger = get_logger()


class OrderAgent(Agent):
    def __init__(self) -> None:
        """Creates the agent for one call: a fresh OrderCapture (the call's
        state and rules), the system prompt, the LLM, and every tool, plus
        LiveKit's end_call tool. Which tools the model may actually use is
        narrowed for each step in llm_node.
        """
        self.capture = OrderCapture()
        self._counted: set[str] = set()  # caller messages already counted
        super().__init__(
            instructions=INSTRUCTIONS,
            llm=inference.LLM(model=LLM_MODEL),
            tools=[*ALL_TOOLS, EndCallTool(end_instructions=END_CALL_INSTRUCTIONS)],
        )

    async def on_enter(self) -> None:
        # The tools reach the call state through the session's userdata.
        """Called by LiveKit when the agent takes over the session. Puts the
        call state into session.userdata so the standalone tools can reach
        it, starts listening for finished agent replies (for read-back
        receipts), and speaks the standard greeting word for word (from
        persona.yaml), so every call opens the same way and the first reply
        can't change the call state.
        """
        self.session.userdata = self.capture
        # Read-back receipts: a "yes" only counts after the read-back played in full.
        self.session.on("conversation_item_added", self._on_item_added)
        self.session.say(GREETING)

    def _on_item_added(self, ev: ConversationItemAddedEvent) -> None:
        """Called for every item added to the conversation. For the agent's own
        replies, tells the call state what was said and whether the caller
        interrupted it, so a read-back only counts as heard if it played in
        full and contained the exact value.

        Args:
            ev: the item just added to the conversation; only finished
                agent messages are used, with their spoken text and
                whether the caller cut them off.
        """
        item = ev.item
        if isinstance(item, llm.ChatMessage) and item.role == "assistant":
            self.capture.on_agent_message(item.text_content or "", item.interrupted)

    async def llm_node(
        self,
        chat_ctx: llm.ChatContext,
        tools: list[llm.Tool],
        model_settings: ModelSettings,
    ) -> AsyncIterable[llm.ChatChunk | str]:
        """Runs before every model call and shapes it; the model still writes
        the words.

        Args:
            chat_ctx: the conversation so far as the model would see it:
                caller and agent messages, tool calls and tool results.
                It is copied before the step note is added, so the
                stored history doesn't change.
            tools: every tool the agent has. Narrowed here to those
                valid for the current step, or to none when only
                phrasing facts.
            model_settings: settings for this model call, mainly
                tool_choice. Switched to "required" at the collection
                steps so the model must call a tool.
        """
        c = self.capture

        # 1) Count a new caller message once in the call state.
        last = _last_conversation_item(chat_ctx)
        user_turn = isinstance(last, llm.ChatMessage) and last.role == "user"
        if user_turn and last.id not in self._counted:
            self._counted.add(last.id)
            c.on_caller_message(last.text_content or "")

        # 2) After code has ended the call, allow exactly one final reply, then
        # nothing.
        if c.step is Step.ENDED:
            if not c.final_words_due:
                return  # final words already spoken; handing off or hanging up
            c.final_words_due = False

        # 3) Right after a tool result (or for the final words), call the model
        # with no tools so it only phrases the facts; a result can't trigger a
        # second, duplicate call (a double-counted miss or a loop).
        if isinstance(last, llm.FunctionCallOutput) or c.step is Step.ENDED:
            tools = []
            note = "Reply to the caller using the facts you were given. "
            if c.step is not Step.ENDED:
                note += STEP_NOTES[c.step]
        # Otherwise offer only the tools valid for the current step, and force a
        # tool call at the collection steps so every caller turn is counted as a
        # value or a miss.
        else:
            names = c.tools_for_step()
            tools = [t for t in tools if t.id in names]
            note = STEP_NOTES[c.step]
            if user_turn and c.must_use_a_tool():
                model_settings = dataclasses.replace(
                    model_settings, tool_choice="required"
                )

        # 4) Add the current step's note as a system message, on a copy so the
        # stored history doesn't change.
        ctx = chat_ctx.copy()
        ctx.add_message(role="system", content=note)

        # No read-back due: stream the model's reply as is.
        expected = c.read_back_due
        if expected is None:
            async for chunk in Agent.default.llm_node(self, ctx, tools, model_settings):
                yield chunk
            return

        # 5) A read-back is due: buffer the reply and check it contains the exact
        # spelling, regenerating up to READ_BACK_RETRIES times. Code checks the
        # structure; the model still chooses the words around it.
        for attempt in range(READ_BACK_RETRIES + 1):
            chunks: list[llm.ChatChunk | str] = []
            text = ""
            calls_tool = False
            async for chunk in Agent.default.llm_node(self, ctx, tools, model_settings):
                chunks.append(chunk)
                if isinstance(chunk, str):
                    text += chunk
                elif chunk.delta:
                    text += chunk.delta.content or ""
                    calls_tool |= bool(chunk.delta.tool_calls)
            if calls_tool or contains_read_back(text, expected):
                for chunk in chunks:
                    yield chunk
                return
            logger.warning(
                "read-back attempt %d missed the spelling: %r", attempt + 1, text
            )
            ctx = ctx.copy()
            ctx.add_message(
                role="system",
                content=f"Your reply must read the value back exactly like this, word "
                f"for word: {spell(expected)}. Then ask if it's correct.",
            )
        # Last resort, so a wrong value is never confirmed: a plain read-back.
        yield f"I have {spell(expected)}. Is that correct?"


def _last_conversation_item(chat_ctx: llm.ChatContext) -> llm.ChatItem | None:
    """Returns the newest item that tells what kind of turn this is: a user or
    assistant message, or a tool call or its result. System messages and other
    items are skipped. llm_node uses it to tell a new caller turn apart from a
    reply to a tool result.

    Args:
        chat_ctx: the conversation so far, oldest item first.
    """
    for item in reversed(chat_ctx.items):
        if isinstance(item, llm.ChatMessage) and item.role in ("user", "assistant"):
            return item
        if isinstance(item, (llm.FunctionCall, llm.FunctionCallOutput)):
            return item
    return None
