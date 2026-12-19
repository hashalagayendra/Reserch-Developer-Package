"""Scaffold for the tool recovery workflow."""

from typing import TypedDict

from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph

from research.execution_errors import ToolExecutionError


class RecoveryState(TypedDict):
    agent_name: str
    agent_task: str
    failed_tool: BaseTool
    capability: str
    error: ToolExecutionError
    tool: BaseTool | None


class ToolRecoveryWorkflow:
    """Accept a failed tool and return a replacement once recovery is implemented."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "deepseek/deepseek-v4-flash",
        *,
        replace_only: bool = False,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.replace_only = replace_only

        graph = StateGraph(RecoveryState)
        graph.add_node("inspect_failure", self._inspect_failure)
        graph.add_edge(START, "inspect_failure")
        graph.add_edge("inspect_failure", END)
        self.graph = graph.compile()

    async def recover_tool(
        self,
        failed_tool: BaseTool,
        *,
        agent_name: str,
        agent_task: str,
        capability: str,
        error: ToolExecutionError,
    ) -> BaseTool | None:
        result = await self.graph.ainvoke({
            "agent_name": agent_name,
            "agent_task": agent_task,
            "failed_tool": failed_tool,
            "capability": capability,
            "error": error,
            "tool": None,
        })
        return result["tool"]

    @staticmethod
    def _inspect_failure(_state: RecoveryState) -> dict[str, BaseTool | None]:
        return {"tool": None}
