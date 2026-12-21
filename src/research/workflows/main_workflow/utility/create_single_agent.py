from typing import List, Any, Optional
from langchain.agents import create_agent
from research.execution_errors import RaiseToolErrorsMiddleware
from langchain_core.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from pydantic import ValidationError
from research.workflows.tool_descovery_workflow.tool_genarator import create_dynamic_api_tool
from research.workflows.tool_descovery_workflow.tool_discovery import APIToolDefinition
from research.workflows.main_workflow.schemas import ExecutableSubAgent


def create_single_agent(
    model_name: str,
    system_prompt: str,
    task: str,
    name: str = "SubAgent",
    tools: Optional[List[Any]] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    response_format: Optional[Any] = None,
    assigned_mcp_tools: Optional[List[BaseTool]] = None,
    provider_name: Optional[str] = None,
    provider_slug: Optional[str] = None,
) -> ExecutableSubAgent:
    """
    Creates an executable LangChain/LangGraph agent by sending model_name, system_prompt, and task.
    Dynamically generates executable tools using create_dynamic_api_tool for each APIToolDefinition or tool dictionary.
    
    Args:
        model_name (str): The LLM model name (e.g. 'deepseek/deepseek-v4-flash').
        system_prompt (str): The system prompt defining the persona and instructions.
        task (str): The specific task assigned to this agent.
        name (str, optional): Name of the agent. Defaults to "SubAgent".
        tools (Optional[List[Any]], optional): Tools or APIToolDefinition items to bind to this agent. Defaults to None (empty list).
        temperature (Optional[float], optional): Model temperature. Defaults to 0.0.
        api_key (str): OpenRouter API key for the agent.
        response_format (Optional[Any], optional): Structured response schema (Pydantic model or schema) to bind to this agent.
        assigned_mcp_tools: Resolved remote MCP tools assigned only to this sub-agent.
        provider_name: Display name of the selected OpenRouter provider.
        provider_slug: OpenRouter routing slug for the selected provider.
        
    Returns:
        ExecutableSubAgent: Pydantic model instance containing agent details, initialized LLM model instance, and compiled executable agent executor.
    """
    agent_tools = tools if tools is not None else []

    # 1. Convert APIToolDefinition instances or tool dictionaries into executable tools using create_dynamic_api_tool
    executable_agent_tools: List[Any] = []
    original_definitions: dict[str, APIToolDefinition] = {}
    for tool in agent_tools:
        if isinstance(tool, APIToolDefinition):
            runnable_tool = create_dynamic_api_tool(tool.model_dump())
            executable_agent_tools.append(runnable_tool)
            original_definitions[runnable_tool.name] = tool.model_copy(deep=True)
        elif isinstance(tool, dict):
            runnable_tool = create_dynamic_api_tool(tool)
            executable_agent_tools.append(runnable_tool)
            try:
                original_definitions[runnable_tool.name] = APIToolDefinition.model_validate(tool)
            except ValidationError:
                # Plain tool dictionaries can still be executable without a full API definition.
                pass
        else:
            executable_agent_tools.append(tool)

    # Combine converted workflow API tools and assigned MCP tools in one executor.
    executable_agent_tools.extend(assigned_mcp_tools or [])
    names = [tool.name for tool in executable_agent_tools]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate tool names assigned to sub-agent {name!r}.")

    # 2. Initialize dedicated LLM model instance
    if not api_key or not api_key.strip():
        raise ValueError("api_key must be a non-empty string.")

    sub_agent_llm = ChatOpenRouter(
        model=model_name,
        temperature=temperature if temperature is not None else 0.0,
        api_key=api_key.strip(),
        openrouter_provider={"only": [provider_slug], "allow_fallbacks": False} if provider_slug else None,
    )

    # 3. Build structured prompt combining system prompt and assigned task
    formatted_prompt = (
        "You are an AI Sub-Agent with the following instructions and role:\n"
        f"{system_prompt.strip()}\n\n"
        "================== ASSIGNED TASK ==================\n"
        f"{task.strip()}\n"
        "===================================================\n\n"
        "Execute the assigned task thoroughly using the available tools when needed."
    )

    if response_format is not None:
        formatted_prompt += (
            "\n\nCRITICAL REQUIREMENT: You MUST provide your final answer strictly adhering to "
            "the required structured response schema."
        )

    # 4. Generate executable Tool-Calling agent with dynamic API tools, system prompt, and response_format
    agent_executor = create_agent(
        model=sub_agent_llm,
        tools=executable_agent_tools,
        system_prompt=formatted_prompt,
        response_format=response_format,
        middleware=[RaiseToolErrorsMiddleware()],
        name=name
    )

    return ExecutableSubAgent(
        name=name,
        system_prompt=system_prompt,
        task=task,
        model_name=model_name,
        provider_name=provider_name,
        provider_slug=provider_slug,
        llm=sub_agent_llm,
        tools=executable_agent_tools,
        api_tool_definitions=original_definitions,
        executor=agent_executor,
        response_format=response_format
    )
