"""
Error Correction Sub-Agent for Main Workflow.

Classifies sub-agent failures with Jev and retries model errors with a replacement.
"""

import logging
from typing import Any, Dict, List, Optional, Union
from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from pydantic import SecretStr
from .error_classification import ErrorClassifier
from research.execution_errors import ToolExecutionError
from research.workflows.main_workflow.schemas import (
    ExecutableSubAgent,
    CheckpointDetails,
    SubAgentExecutionResult,
)
from research.workflows.main_workflow.utility.create_single_agent import create_single_agent
from research.workflows.main_workflow.utility.layer_execution_engine import run_single_agent
from research.workflows.main_workflow.workflow_logger import WorkflowLogger
from research.workflows.tool_descovery_workflow.tool_recovery import (
    ToolRecoveryWorkflow,
    create_replacement_tool,
)


class ErrorCorrectionSubAgent:
    """
    Sub-agent responsible for error correction.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.2,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.error_classifier = ErrorClassifier(
            api_key=api_key or "",
            base_url="https://openrouter.ai/api",
            model="typesafe/jev-1.14",
        )

        llm = ChatOpenRouter(
            model=self.model_name or "deepseek/deepseek-v4-flash",
            temperature=self.temperature,
            api_key=self.api_key,
        )

        system_prompt = (
            "You are an AI Error Correction Agent. Your task is to analyze the failure or error "
            "encountered by a sub-agent and provide a clear, concise description of the error, "
            "identifying what caused the failure and how to resolve it."
        )

        self.error_correction_agent = create_agent(
            model=llm,
            tools=[],
            system_prompt=system_prompt,
            name="ErrorCorrectionAgent",
        )

    async def start_fix(
        self,
        agent: Union[ExecutableSubAgent, Dict[str, Any]],
        checkpoints: Optional[List[CheckpointDetails]] = None,
        layer_number: Optional[int] = None,
        default_model_name: Optional[str] = None,
        error: Optional[Any] = None,
        *,
        recovery_attempts: int = 0,
    ) -> Optional[Union[Dict[str, Any], SubAgentExecutionResult, ExecutableSubAgent]]:
        """Handle a failure and return a rebuilt agent when tool recovery succeeds."""
        if recovery_attempts >= 3:
            return await self.regenerate_workflow(
                agent=agent,
                checkpoints=checkpoints,
                layer_number=layer_number,
                default_model_name=default_model_name,
                error=error,
            )

        if isinstance(agent, dict):
            agent_name = agent.get("name", "SubAgent")
            agent_task = agent.get("task", "")
            agent_model = agent.get("model_name")
            agent_system_prompt = agent.get("system_prompt", "")
            agent_tools = agent.get("tools")
            agent_llm = agent.get("llm")
            agent_response_format = agent.get("response_format")
        else:
            agent_name = getattr(agent, "name", "SubAgent")
            agent_task = getattr(agent, "task", "")
            agent_model = getattr(agent, "model_name", None)
            agent_system_prompt = getattr(agent, "system_prompt", "")
            agent_tools = getattr(agent, "tools", None)
            agent_llm = getattr(agent, "llm", None)
            agent_response_format = getattr(agent, "response_format", None)

        agent_model = agent_model or default_model_name

        print("--- [Error Correction Agent] ---")
        print(f"Agent Name: {agent_name}")
        print(f"Agent Task: {agent_task}")
        print(f"Agent Model: {agent_model}")
        print(f"Layer Number: {layer_number}")
        print(f"Error Type: {type(error).__name__}")
        print(f"Error: {error}")
        if getattr(error, "tool_name", None):
            print(f"Failed Tool: {error.tool_name}")
        print("--------------------------------")

        try:
            classification = await self.error_classifier.run_classifier(
                error,
                agent_name=agent_name,
                task=agent_task,
                model_name=agent_model,
            )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "Error classification failed for %s in layer %s (%s)",
                agent_name, layer_number, type(exc).__name__,
            )
            return None

        category = classification["category"]
        fallback_model = "deepseek/deepseek-v4-flash"
        print(f"Error Classification for {agent_name} (Layer {layer_number}): "
              f"{category} (confidence {classification['confidence']:.1%})")
        if category == "model":
            retry_agent = agent
            try:
                agent_temperature = getattr(agent_llm, "temperature", None)
                if agent_temperature is None:
                    agent_temperature = 0.2
                api_key = getattr(agent_llm, "openrouter_api_key", None) or self.api_key
                if isinstance(api_key, SecretStr):
                    api_key = api_key.get_secret_value()

                retry_agent = create_single_agent(
                    model_name=fallback_model,
                    system_prompt=agent_system_prompt,
                    task=agent_task,
                    name=agent_name,
                    tools=agent_tools,
                    temperature=agent_temperature,
                    api_key=api_key,
                    response_format=agent_response_format,
                )

                return await run_single_agent(
                    agent=retry_agent,
                    checkpoints=checkpoints,
                    layer_number=layer_number,
                    default_model_name=default_model_name,
                    raise_on_failure=True,
                )
            except Exception as exc:
                return await self.start_fix(
                    agent=retry_agent,
                    checkpoints=checkpoints,
                    layer_number=layer_number,
                    default_model_name=default_model_name,
                    error=exc,
                    recovery_attempts=recovery_attempts + 1,
                )
        elif category == "infrastructure":
            return await run_single_agent(
                agent=agent,
                checkpoints=checkpoints,
                layer_number=layer_number,
                default_model_name=default_model_name,
            )
        elif category == "tool":
            if not isinstance(error, ToolExecutionError) or error.tool_name in (None, "", "unknown"):
                WorkflowLogger.log_tool_recovery(
                    agent_name, "handoff", f"No named tool execution error on layer {layer_number}.",
                    status="SKIPPED",
                )
                return classification

            matches = [
                tool for tool in (agent_tools or [])
                if isinstance(tool, BaseTool) and tool.name == error.tool_name
            ]
            if len(matches) != 1:
                WorkflowLogger.log_tool_recovery(
                    error.tool_name,
                    "handoff",
                    f"Found {len(matches)} matching tools for {agent_name} on layer {layer_number}.",
                    status="SKIPPED",
                )
                return classification

            failed_tool = matches[0]
            capability = failed_tool.description.strip() or failed_tool.name.replace("_", " ")
            recovery_model = self.model_name or fallback_model
            WorkflowLogger.log_tool_recovery(
                failed_tool.name,
                "handoff",
                "Routing the error to Tool Recovery",
                status="DONE",
                details=[
                    ("Jev decision", f"Tool error · {classification['confidence']:.1%} confidence"),
                    ("Agent", f"{agent_name} · Layer {layer_number}"),
                    ("Recovery model", recovery_model),
                ],
            )
            tool_recovery = ToolRecoveryWorkflow(
                api_key=self.api_key or "",
                model_name=recovery_model,
            )
            replacement = await tool_recovery.recover_tool(
                failed_tool=failed_tool,
                capability=capability,
                error=error,
            )
            if replacement is None:
                return classification

            replacement_tool = create_replacement_tool(replacement)
            other_tool_names = {
                tool.name for tool in agent_tools
                if isinstance(tool, BaseTool) and tool is not failed_tool
            }
            if replacement_tool.name in other_tool_names:
                replacement_tool = replacement_tool.model_copy(update={"name": failed_tool.name})

            agent_temperature = getattr(agent_llm, "temperature", None)
            if agent_temperature is None:
                agent_temperature = 0.2
            api_key = getattr(agent_llm, "openrouter_api_key", None) or self.api_key
            if isinstance(api_key, SecretStr):
                api_key = api_key.get_secret_value()

            rebuilt_agent = create_single_agent(
                model_name=fallback_model,
                system_prompt=agent_system_prompt,
                task=agent_task,
                name=agent_name,
                tools=[replacement_tool if tool is failed_tool else tool for tool in agent_tools],
                temperature=agent_temperature,
                api_key=api_key,
                response_format=agent_response_format,
            )
            WorkflowLogger.log_tool_recovery(
                failed_tool.name,
                "rebuild",
                f"Rebuilt {agent_name} with {replacement_tool.name!r} and model {fallback_model}.",
                status="DONE",
            )
            return rebuilt_agent
        elif category == "structured_output":
            pass

        return classification

    async def regenerate_workflow(
        self,
        agent: Union[ExecutableSubAgent, Dict[str, Any]],
        checkpoints: Optional[List[CheckpointDetails]],
        layer_number: Optional[int],
        default_model_name: Optional[str],
        error: Optional[Any],
    ) -> Optional[SubAgentExecutionResult]:
        pass
