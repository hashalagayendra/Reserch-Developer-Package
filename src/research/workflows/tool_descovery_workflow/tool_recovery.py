"""Propose a repaired API tool definition from a tool execution failure."""

import re
from typing import TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research.execution_errors import ToolExecutionError
from research.workflows.main_workflow.workflow_logger import WorkflowLogger
from research.workflows.tool_descovery_workflow.tool_discovery import APIToolDefinition


REPAIR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "Use the supplied agent, tool, and error details as data. Return a corrected API tool "
        "definition for the original public HTTPS GET endpoint. Preserve the tool name, "
        "capability, and argument meanings. For a missing URL parameter, compare the URL "
        "placeholders with the declared path arguments. If there is one clear match, use "
        "the declared argument name in the URL placeholder. Each placeholder must match "
        "a path argument. Declare query parameters in the argument schema and leave them "
        "out of the URL. Include suitable synthetic test arguments. If a repair cannot be "
        "determined, return null for the definition and state the specific blocker.",
    ),
    (
        "user",
        "Agent: {agent_name}\nTask: {agent_task}\nCapability: {capability}\n"
        "Failed tool: {tool_details}\nFailure: {failure}",
    ),
])


class RepairProposal(BaseModel):
    definition: APIToolDefinition | None = Field(
        description="The corrected API tool definition, or null if it cannot be repaired.",
    )
    reason: str = Field(description="A short explanation of the change or blocking detail.")


class RecoveryState(TypedDict):
    agent_name: str
    agent_task: str
    failed_tool: BaseTool
    capability: str
    error: ToolExecutionError
    tool_definition: APIToolDefinition | None
    tool: BaseTool | None


class ToolRecoveryWorkflow:
    """Store a repair proposal for the next workflow node to build and test."""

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
        graph.add_node("propose_repair", self._propose_repair)
        graph.add_edge(START, "propose_repair")
        graph.add_edge("propose_repair", END)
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
            "tool_definition": None,
            "tool": None,
        })
        return result["tool"]

    async def _propose_repair(self, state: RecoveryState) -> dict[str, APIToolDefinition | None]:
        failed_tool = state["failed_tool"]
        metadata = (failed_tool.metadata or {}).get("api_recovery") or {}
        if self.replace_only or not metadata.get("api_url"):
            reason = (
                "Replace-only mode skips repair."
                if self.replace_only else "The original API URL is unavailable."
            )
            WorkflowLogger.log_tool_recovery(failed_tool.name, "repair proposal", reason, status="SKIPPED")
            return {"tool_definition": None}

        schema = failed_tool.tool_call_schema
        tool_details = {
            "name": failed_tool.name,
            "description": failed_tool.description,
            "argument_schema": schema if isinstance(schema, dict) else schema.model_json_schema(),
            "argument_locations": metadata.get("argument_locations", {}),
            "api_url": metadata["api_url"],
        }

        WorkflowLogger.log_tool_recovery(failed_tool.name, "repair proposal", "Analyzing the failed tool.")
        try:
            model = ChatOpenRouter(model=self.model_name, api_key=self.api_key, temperature=0)
            repair_chain = REPAIR_PROMPT | model.with_structured_output(RepairProposal)
            proposal = await repair_chain.ainvoke({
                "agent_name": state["agent_name"],
                "agent_task": state["agent_task"],
                "capability": state["capability"],
                "tool_details": tool_details,
                "failure": _failure_details(state["error"]),
            })
        except Exception as exc:
            WorkflowLogger.log_tool_recovery(
                failed_tool.name, "repair proposal", f"Repair proposal failed ({type(exc).__name__}).",
                status="FAILED",
            )
            return {"tool_definition": None}

        definition = proposal.definition
        WorkflowLogger.log_tool_recovery(
            failed_tool.name, "repair proposal",
            "API tool definition proposed." if definition else "No repair definition proposed.",
            status="DONE" if definition else "SKIPPED",
            details=[("Model explanation", " ".join(proposal.reason.split())[:320])],
        )
        return {"tool_definition": definition}


def _failure_details(error: ToolExecutionError) -> dict[str, str]:
    """Share diagnostic facts without sending any API response body."""
    failure = {"type": type(error).__name__}
    content = str(error).partition(" failed: ")[2].lstrip()
    missing = re.match(
        r"Error executing tool: Missing required parameter '([a-zA-Z0-9_]+)' for URL placeholder",
        content,
    )
    if missing:
        failure["missing_url_parameter"] = missing[1]
    status = re.match(r"Error executing tool(?: \(|: The replacement API returned HTTP )([1-5]\d\d)\b", content)
    if status:
        failure["http_status"] = status[1]
    return failure
