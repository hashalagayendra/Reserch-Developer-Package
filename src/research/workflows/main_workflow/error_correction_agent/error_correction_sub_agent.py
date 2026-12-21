"""
Error Correction Sub-Agent for Main Workflow.

Classifies sub-agent failures with Jev and runs a single recovery attempt.
"""

import logging
from typing import Any, Dict, List, Optional, Union
from langchain.agents import create_agent
from langchain_core.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from pydantic import SecretStr
from .error_classification import ErrorClassifier
from .infrastructure_recovery import InfrastructureRecoveryAgent
from research.execution_errors import ToolExecutionError
from research.workflows.main_workflow.schemas import (
    ExecutableSubAgent,
    CheckpointDetails,
    SubAgentExecutionResult,
)
from research.workflows.main_workflow.utility.create_single_agent import create_single_agent
from research.workflows.main_workflow.utility.layer_execution_engine import run_single_agent
from research.workflows.main_workflow.workflow_logger import WorkflowLogger
from research.workflows.tool_descovery_workflow.tool_recovery import ToolRecoveryWorkflow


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
        self.infrastructure_recovery_agent = InfrastructureRecoveryAgent(llm)

    async def start_fix(
        self,
        agent: Union[ExecutableSubAgent, Dict[str, Any]],
        checkpoints: Optional[List[CheckpointDetails]] = None,
        layer_number: Optional[int] = None,
        default_model_name: Optional[str] = None,
        error: Optional[Any] = None,
    ) -> Optional[SubAgentExecutionResult]:
        """Run one recovery attempt and return its result if available."""
        if isinstance(agent, dict):
            agent_name = agent.get("name", "SubAgent")
            agent_task = agent.get("task", "")
            agent_model = agent.get("model_name")
            agent_system_prompt = agent.get("system_prompt", "")
            agent_tools = agent.get("tools")
            api_tool_definitions = agent.get("api_tool_definitions") or {}
            agent_llm = agent.get("llm")
            agent_response_format = agent.get("response_format")
            agent_provider_slug = agent.get("provider_slug")
        else:
            agent_name = getattr(agent, "name", "SubAgent")
            agent_task = getattr(agent, "task", "")
            agent_model = getattr(agent, "model_name", None)
            agent_system_prompt = getattr(agent, "system_prompt", "")
            agent_tools = getattr(agent, "tools", None)
            api_tool_definitions = getattr(agent, "api_tool_definitions", {}) or {}
            agent_llm = getattr(agent, "llm", None)
            agent_response_format = getattr(agent, "response_format", None)
            agent_provider_slug = getattr(agent, "provider_slug", None)

        agent_model = agent_model or default_model_name

        try:
            classification = await self.error_classifier.run_classifier(
                error,
                agent_name=agent_name,
                task=agent_task,
                model_name=agent_model,
            )
        except Exception as exc:
            WorkflowLogger.log_recovery_decision(
                agent_name, layer_number, f"Classification failed ({type(exc).__name__})",
                "Keep the original error",
            )
            return None

        category = classification["category"]
        fallback_model = "deepseek/deepseek-v4-flash"
        action = {
            "model": f"Retry with fallback model {fallback_model}",
            "infrastructure": "Select an alternate OpenRouter provider",
            "tool": "Start tool recovery",
        }.get(category, "Keep the original error")
        WorkflowLogger.log_recovery_decision(
            agent_name, layer_number, category.replace("_", " ").capitalize(),
            action, confidence=classification["confidence"],
        )
        if category == "model":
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
                logging.getLogger(__name__).warning(
                    "Model recovery failed for %s in layer %s (%s)",
                    agent_name, layer_number, type(exc).__name__,
                )
                return None
        elif category == "infrastructure":
            try:
                api_key = getattr(agent_llm, "openrouter_api_key", None) or self.api_key
                if isinstance(api_key, SecretStr):
                    api_key = api_key.get_secret_value()
                if not agent_model or not api_key:
                    return None

                replacement = await self.infrastructure_recovery_agent.select_replacement(
                    model_name=agent_model,
                    provider_slug=agent_provider_slug,
                    api_key=api_key,
                    error=error,
                    needs_tools=bool(agent_tools),
                    needs_structured_output=agent_response_format is not None,
                    recovery_api_key=self.api_key,
                )
                if replacement is None:
                    return None

                temperature = getattr(agent_llm, "temperature", None)
                rebuilt_agent = create_single_agent(
                    model_name=replacement.model_name,
                    provider_name=replacement.provider_name,
                    provider_slug=replacement.provider_slug,
                    system_prompt=agent_system_prompt,
                    task=agent_task,
                    name=agent_name,
                    tools=agent_tools,
                    temperature=temperature,
                    api_key=api_key,
                    response_format=agent_response_format,
                )
                rebuilt_agent.api_tool_definitions.update(api_tool_definitions)
                WorkflowLogger.log_recovery_decision(
                    agent_name, layer_number, "Infrastructure",
                    f"Run rebuilt agent on {replacement.provider_name} ({replacement.provider_slug})",
                )
                return await run_single_agent(
                    agent=rebuilt_agent,
                    checkpoints=checkpoints,
                    layer_number=layer_number,
                    default_model_name=default_model_name,
                    raise_on_failure=True,
                )
            except Exception as exc:
                logging.getLogger(__name__).warning(
                    "Infrastructure recovery failed for %s in layer %s (%s)",
                    agent_name, layer_number, type(exc).__name__,
                )
                return None
        elif category == "tool":
            if not isinstance(error, ToolExecutionError) or error.tool_name in (None, "", "unknown"):
                WorkflowLogger.log_tool_recovery(
                    agent_name, "handoff", f"No named tool execution error on layer {layer_number}.",
                    status="SKIPPED",
                )
                return None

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
                return None

            failed_tool = matches[0]
            capability = failed_tool.description.strip() or failed_tool.name.replace("_", " ")
            recovery_model = self.model_name or fallback_model
            with WorkflowLogger.tool_recovery_view(agent_name, failed_tool.name):
                try:
                    tool_recovery = ToolRecoveryWorkflow(
                        api_key=self.api_key or "",
                        model_name=recovery_model,
                        find_alternate_tools_only=False,
                    )
                    replacement_tool = await tool_recovery.recover_tool(
                        failed_tool=failed_tool,
                        original_definition=api_tool_definitions.get(failed_tool.name),
                        agent_name=agent_name,
                        agent_task=agent_task,
                        capability=capability,
                        error=error,
                    )
                    if replacement_tool is None:
                        return None
                except Exception as recovery_error:
                    WorkflowLogger.log_tool_recovery(
                        failed_tool.name, "result", f"Tool workflow failed ({type(recovery_error).__name__}).",
                        status="FAILED",
                    )
                    return None

                try:
                    temperature = getattr(agent_llm, "temperature", None)
                    api_key = getattr(agent_llm, "openrouter_api_key", None) or self.api_key
                    if isinstance(api_key, SecretStr):
                        api_key = api_key.get_secret_value()

                    rebuilt_agent = create_single_agent(
                        model_name=agent_model or fallback_model,
                        system_prompt=agent_system_prompt,
                        task=agent_task,
                        name=agent_name,
                        tools=[replacement_tool if tool is failed_tool else tool for tool in agent_tools],
                        temperature=temperature if temperature is not None else 0.2,
                        api_key=api_key,
                        response_format=agent_response_format,
                    )
                    WorkflowLogger.log_tool_recovery(
                        failed_tool.name, "retry", f"Retrying {agent_name!r} with the verified tool.",
                    )
                    result = await run_single_agent(
                        agent=rebuilt_agent,
                        checkpoints=checkpoints,
                        layer_number=layer_number,
                        default_model_name=default_model_name,
                        raise_on_failure=True,
                        required_tool_name=failed_tool.name,
                    )
                except Exception as retry_error:
                    WorkflowLogger.log_tool_recovery(
                        failed_tool.name, "retry", f"Agent retry failed ({type(retry_error).__name__}).",
                        status="FAILED",
                    )
                    return None

                WorkflowLogger.log_tool_recovery(
                    failed_tool.name, "retry", "The rebuilt agent used the verified tool.", status="PASSED",
                )
                return result
        return None
