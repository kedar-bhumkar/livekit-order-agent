"""Entry point. The Dockerfile, CI and `lk agent dev/console/deploy` run this file;
the agent itself lives in the order_agent package."""

from dotenv import load_dotenv
from livekit.agents import AgentServer, JobContext, cli

from order_agent.agent.session import run_call
from order_agent.utils.constants import AGENT_NAME

load_dotenv(".env.local")

server = AgentServer()


@server.rtc_session(agent_name=AGENT_NAME)
async def entrypoint(ctx: JobContext) -> None:
    """Runs once per call. LiveKit dispatches each new room whose dispatch names
    `order-agent` (a phone call through the dispatch rule, or an Agent Console
    session) to this function, which hands it to run_call to set up the voice
    pipeline and the agent.

    Args:
        ctx: LiveKit's job for this call: the room the caller is in, plus
            hooks to connect, log and shut down.
    """
    await run_call(ctx)


if __name__ == "__main__":
    cli.run_app(server)
