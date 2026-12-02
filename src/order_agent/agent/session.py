"""One phone call: the voice pipeline, silence handling, and ending the call."""

from livekit.agents import (
    AgentSession,
    AgentStateChangedEvent,
    JobContext,
    STTContextOptions,
    TurnHandlingOptions,
    UserStateChangedEvent,
    inference,
    room_io,
)
from livekit.plugins import ai_coustics

from order_agent.agent.order_agent import OrderAgent
from order_agent.agent.prompts import PERSONA
from order_agent.api.handoff_api import hand_off_to_rep
from order_agent.models.call import End
from order_agent.service.order_capture import OrderCapture
from order_agent.utils.constants import (
    ENDPOINTING_MIN_DELAY_S,
    SILENCE_TIMEOUT_S,
    STT_KEYTERMS,
    STT_MODEL,
)


async def run_call(ctx: JobContext) -> None:
    """Sets up and starts one phone call: builds the voice pipeline (speech-to-text
    biased toward the spelling alphabet, the turn detector, the persona's
    voice, noise cancellation), turns off preemptive generation so the call
    state can't advance twice in one turn, creates the agent, attaches the
    silence and end-of-call handlers, then joins the room.

    Args:
        ctx: LiveKit's job for this call: the room to join, and hooks to
            connect, delete the room and shut down.
    """
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        stt=inference.STT(model=STT_MODEL),
        stt_context_options=STTContextOptions(
            keyterms=STT_KEYTERMS, keyterm_detection={"enabled": True}
        ),
        tts=inference.TTS(model=PERSONA.voice.tts_model, voice=PERSONA.voice.voice_id),
        turn_handling=TurnHandlingOptions(
            turn_detection=inference.TurnDetector(),
            # Wait a little longer than the default before ending the caller's turn,
            # so phone speech recognition delivers the full transcript first.
            endpointing={"min_delay": ENDPOINTING_MIN_DELAY_S},
            # Off: a speculative reply started before the caller finishes would run the
            # Python capture step early and could change the call state twice.
            preemptive_generation={"enabled": False},
        ),
        # Emotion tags acted out by the voice; set by the persona (off = neutral).
        expressive=PERSONA.voice.expressive,
        user_away_timeout=SILENCE_TIMEOUT_S,
    )

    agent = OrderAgent()
    watch_silence(session, agent.capture)
    end_call_after_final_words(ctx, session, agent.capture)

    await session.start(
        agent=agent,
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )
    await ctx.connect()


def watch_silence(session: AgentSession, capture: OrderCapture) -> None:
    """Registers the silence handler. The session marks the caller "away" after
    SILENCE_TIMEOUT_S seconds in which neither side speaks. Each time, the call
    state decides what happens (check in, re-ask, offer a rep, or say goodbye
    and end the call) and the model words it, with tools disabled so a check-in
    can't change the call by itself. Final words can't be interrupted.

    Args:
        session: the running voice session; it raises the "away" state and
            speaks the replies.
        capture: the call state for this call (OrderCapture): steps,
            counters, pending and confirmed values. It decides what each
            silence leads to.
    """

    def on_user_state(ev: UserStateChangedEvent) -> None:
        """Reacts to the caller's state changing. Only "away" matters: re-arms
        the timer so the next silence is detected too, asks the call state
        what to do, and has the model say it.

        Args:
            ev: the caller's new state ("listening", "speaking" or
                "away"); "away" means nobody has spoken for
                SILENCE_TIMEOUT_S seconds.
        """
        if ev.new_state != "away":
            return
        # Back from "away" to "listening", or the next silence would go unnoticed.
        session.reset_away_timer()
        instructions = capture.on_silence()
        if instructions:
            session.generate_reply(
                instructions=instructions,
                tool_choice="none",
                allow_interruptions=capture.end is None,
            )

    session.on("user_state_changed", on_user_state)


def end_call_after_final_words(
    ctx: JobContext, session: AgentSession, capture: OrderCapture
) -> None:
    """Registers the handler that ends the call. When the call state decides the
    call is over (a handoff or a long silence), it sets capture.end and lets the
    model speak one final reply. This waits until that reply has finished
    playing, records the handoff (stub) if there is one, and deletes the room,
    which disconnects a phone caller.

    Args:
        ctx: LiveKit's job for this call, used to delete the room and shut
            down.
        session: the running voice session, whose agent-state changes show
            when the final words have finished.
        capture: the call state for this call (OrderCapture): steps,
            counters, pending and confirmed values. Its `end` field says
            whether and why the call should end.
    """
    ending = False

    async def delete_room() -> None:
        # Deleting the room disconnects everyone, including a phone caller.
        """Shutdown callback: deletes the LiveKit room, which disconnects every
        participant, including the caller on the phone line.
        """
        await ctx.delete_room()

    def on_agent_state(ev: AgentStateChangedEvent) -> None:
        """Watches the agent's state. The first time it goes from speaking back
        to listening after capture.end is set, the final words are done:
        hand off if needed, then shut the job down. The `ending` flag makes
        sure this runs only once.

        Args:
            ev: the agent's state change; speaking -> listening means
                the last reply has finished playing.
        """
        nonlocal ending
        if capture.end is None or ending:
            return
        if ev.old_state == "speaking" and ev.new_state == "listening":
            ending = True
            if capture.end is End.HANDOFF:
                hand_off_to_rep(ctx.room.name, capture)
            ctx.add_shutdown_callback(delete_room)
            ctx.shutdown(reason=capture.end.value)

    session.on("agent_state_changed", on_agent_state)
