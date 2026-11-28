"""Claude Code as an external agent system (real CLI or explicit mock)."""

from .launcher import ClaudeCodeAgent, build_command, check_cli
from .prompt_template import render_task
from .tool_bridge import SelectionBroker, ToolBridge

__all__ = ["ClaudeCodeAgent", "build_command", "check_cli", "render_task", "SelectionBroker", "ToolBridge"]
