<a href="https://livekit.io/">
  <img src="./.github/assets/livekit-mark.png" alt="LiveKit logo" width="100" height="100">
</a>

# Order Status Voice Agent

A phone agent that tells callers the status of their online order. It asks for the
eight-character order number and the five-digit zip code, reads each one back with a
spelling alphabet ("A as in alpha, B as in bravo, one, two..."), looks the order up,
and says the status, the item, and the expected or delivered date.

It's built with [LiveKit Agents for Python](https://github.com/livekit/agents) and runs
on [LiveKit Cloud](https://cloud.livekit.io/). The models run through
[LiveKit Inference](https://docs.livekit.io/agents/models/inference/), so the only
credentials you need are your LiveKit project's.

## How it works

The language model listens to the caller and writes every reply, but **code owns
the call**. When the model thinks the caller said something important, it calls a
tool. Code then checks the value, applies the rules, and returns facts as JSON for the
model to phrase.

- **Values are checked against what was actually said.** If the model reports an
  order number whose characters aren't in the caller's words, it's rejected as a guess.
- **Read-backs are enforced.** A reply that should read a value back must contain the
  exact spelling. If it doesn't, the reply is regenerated, and after that a fixed
  read-back is used.
- **A "yes" only counts after the full read-back.** The read-back has to play without
  interruption, and the yes has to come in a later caller message.
- **Each step only offers its own tools.** At the zip-code step, for example, the
  model can't confirm an order number.
- **Retry limits and escalation live in code.** Unclear answers, wrong formats,
  silence, failed lookups and off-topic requests are counted. Each leads to a re-ask
  with a hint, then an offer of a service representative, then a polite end to the call.
- **Order details are never leaked.** An order is returned only when both the order
  number and the zip code match.

```mermaid
sequenceDiagram
    participant Caller
    participant LK as LiveKit session
    participant Node as OrderAgent.llm_node
    participant LLM as Model
    participant Cap as OrderCapture (call state)

    Caller->>LK: "A B 1 2 C D 3 4"
    LK->>Node: caller turn
    Node->>LLM: only this step's tools, tool call required
    LLM-->>Cap: record_order_number("AB12CD34")
    Cap-->>LLM: {"result":"read_back","read_back":"A as in alpha, ..."}
    LLM-->>Node: reply with the read-back
    Node-->>Caller: exact spelling checked, then spoken
    Caller->>LK: "Yes"
    LLM-->>Cap: confirm_order_number()
    Note over Cap: Same for the zip code, then the lookup
    Cap-->>LLM: {"result":"order_found","status":"shipped",...}
    LLM-->>Caller: "Your wireless headphones have shipped..."
```

A typical call goes through these steps: greeting ("How can I help?"), order number,
read-back and confirmation, zip code, read-back and confirmation, lookup, the status,
and follow-ups. The caller can ask for a person at any point, correct a single
character ("the fourth one is M as in Mike"), or go back and change the order number.

## Project structure

```text
src/
  agent.py                     Entry point: registers the agent with LiveKit
  order_agent/
    agent/
      session.py               Voice pipeline, silence handling, ending the call
      order_agent.py           The Agent: limits tools per step, enforces read-backs
      prompts.py               System prompt and per-step notes
    service/order_capture.py   Call state: checks, steps, retry limits, lookup
    tools/                     Tools the model calls (order, zip, rep, menu)
    api/
      orders_api.py            Order lookup (in-memory sample data; replace it)
      handoff_api.py           Handoff to a service rep (stub; logs a record)
    models/                    Step and End enums, Order, Persona
    utils/
      constants.py             Models, timeouts and retry limits
      spelling.py              Phonetic spelling and read-back checks
config/persona.yaml            Name, role, voice, tone, greeting and goodbye
telephony/                     SIP inbound trunk and dispatch rule
tests/unit/                    Fast tests for the call logic (no network)
tests/evals/                   Conversation tests against real models
scenarios.yaml                 Simulated-caller scenarios for LiveKit simulations
```

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/), which manages Python
  and the dependencies.
- The [LiveKit CLI](https://docs.livekit.io/intro/basics/cli/):
  - macOS: `brew install livekit-cli`
  - Linux: `curl -sSL https://get.livekit.io/cli | bash`
  - Windows: `winget install LiveKit.LiveKitCLI`
- A [LiveKit Cloud](https://cloud.livekit.io/) project.

### Setup

```console
uv sync
lk cloud auth
lk app env -w          # writes LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET to .env.local
```

`.env.local` is git-ignored. `.env.example` lists the variables it needs.

### Run it

```console
lk agent console       # talk to the agent in your terminal
lk agent dev           # connect to LiveKit Cloud (Agent Console, frontend or phone)
```

To try it, use one of the sample orders in `src/order_agent/api/orders_api.py`:

| Order number | Zip code | Status |
|---|---|---|
| `AB12CD34` | `94107` | shipped, wireless headphones |
| `XK9M2P7Q` | `10001` | processing, standing desk |
| `7TR4ZB1N` | `60614` | delivered, coffee grinder |

To check a change one text turn at a time and see every tool call, use the
[agent debugger](https://docs.livekit.io/testing/debugger/):

```console
lk agent debugger start
lk agent debugger say "I'd like to check on my order"
lk agent debugger stop
```

## Configuration

### Persona and voice

`config/persona.yaml` sets the agent's name, role, tone, phrasing rules, how it
expresses sympathy, the greeting and the goodbye. It also sets the text-to-speech
model, the voice, and whether expressive mode is on. The file is validated at startup,
so a typo fails fast instead of in the middle of a call. To keep several personas,
copy the file and set `PERSONA_FILE` to the copy's path.

### Models, timeouts and limits

These are in `src/order_agent/utils/constants.py`:

| Setting | Default | What it does |
|---|---|---|
| `LLM_MODEL` | `google/gemma-4-31b-it` | Language model |
| `STT_MODEL` | `assemblyai/assemblyai-stt-3-7-realtime-agent` | Speech-to-text |
| `STT_KEYTERMS` | spelling-alphabet words | Biases speech recognition |
| `SILENCE_TIMEOUT_S` | `10.0` | Silence before the agent checks in |
| `ENDPOINTING_MIN_DELAY_S` | `0.8` | Pause before a caller's turn can end |
| `MAX_UNCLEAR_REASKS` | `2` | Unclear answers before offering a rep |
| `MAX_INVALID_REASKS` | `3` | Wrong-format values before handing off |
| `MAX_SILENCE_REASKS` | `2` | Silent check-ins before offering a rep |
| `MAX_LOOKUP_RETRIES` | `1` | Failed lookups before handing off |
| `MAX_OFF_TOPIC_REDIRECTS` | `2` | Off-topic requests before ending the call |

Available models are listed in the LiveKit docs for
[LLM](https://docs.livekit.io/agents/models/llm/),
[STT](https://docs.livekit.io/agents/models/stt/) and
[TTS](https://docs.livekit.io/agents/models/tts/).

## Connecting your systems

- **Orders.** Replace the body of `search_order` in
  `src/order_agent/api/orders_api.py` with a call to your order system. Keep the
  signature: it receives a confirmed order number such as `"AB12CD34"` and a zip code
  such as `"94107"`, and returns an `Order` or `None`.
- **Handoff to a person.** `hand_off_to_rep` in `src/order_agent/api/handoff_api.py`
  is a stub. It appends a record to `logs/handoffs.jsonl` (git-ignored, because it
  holds caller details) and then the call ends. For a real transfer, use a SIP trunk
  that supports transfers (for example Twilio Elastic SIP) and replace it with a cold
  transfer (`TransferSIPParticipant`) or LiveKit's `WarmTransferTask`.

## Telephony

`telephony/inbound-trunk.json` defines the inbound SIP trunk. Replace `+1XXXXXXXXXX`
with your number. `telephony/dispatch-rule.json` puts each call in its own room and
dispatches the agent named `order-agent`, which must match `AGENT_NAME` in
`constants.py`. Create both with the LiveKit CLI:

```console
lk sip inbound create telephony/inbound-trunk.json
lk sip dispatch create telephony/dispatch-rule.json
```

See the [telephony docs](https://docs.livekit.io/telephony/) for details.

## Testing

```console
uv run pytest tests/unit                                   # call logic, no network
uv run pytest tests/evals -s                               # real models; needs .env.local
lk agent simulate text --scenarios scenarios.yaml --yes    # simulated callers
```

`scenarios.yaml` covers the happy path, character corrections, a wrong zip code
(no details leaked), gibberish and too-short answers, asking for a person, going back
to change the order number, off-topic requests, and declining the rep offer.

The GitHub Actions workflows run `ruff` on pushes and pull requests to `main`, and
the simulations on every merge to `main`. The simulations need `LIVEKIT_URL`,
`LIVEKIT_API_KEY` and `LIVEKIT_API_SECRET` set as
[repository secrets](https://docs.github.com/en/actions/security-for-github-actions/security-guides/using-secrets-in-github-actions).

Before committing, format and lint the code:

```console
uv run ruff format
uv run ruff check
```

## Deploying

```console
lk agent deploy
```

This builds the `Dockerfile` and deploys the agent to LiveKit Cloud. Stream its logs
with `lk agent logs`. See the [deployment guide](https://docs.livekit.io/deploy/agents/).

## License

MIT. See [LICENSE](LICENSE).
