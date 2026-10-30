"""The agent layer: a case session (tools, draft, checks, log) and the agents that drive it.

model_agent (conductor.agent.model) needs the optional `anthropic` package: pip install conductor[agent].
"""

from conductor.agent.scripted import scripted_agent
from conductor.agent.session import DECISIONS, TOOLS, CaseSession, SessionResult

__all__ = ["CaseSession", "SessionResult", "TOOLS", "DECISIONS", "scripted_agent"]
