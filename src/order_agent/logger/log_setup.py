"""Loggers for the order agent.

LiveKit's CLI configures logging output (level, format, JSON in production), so
this only hands out named loggers under one "agent" root.
"""

import logging


def get_logger(name: str = "") -> logging.Logger:
    """Returns the "agent" logger, or a named child of it (get_logger("tools")
    gives "agent.tools"), so every module's log lines share one prefix and can
    be filtered together. Output format and level come from LiveKit's CLI.

    Args:
        name: the part of the agent the logger is for ("tools", "handoff");
            empty for the top-level "agent" logger.
    """
    return logging.getLogger(f"agent.{name}" if name else "agent")
