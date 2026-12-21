from typing import List, Dict, Any, Union, Optional
from langchain_core.tools import BaseTool
from research.workflows.main_workflow.schemas import (
    NonExecutableSubAgentConfig,
    NonExecutableLayerConfig,
    OrchestratorOutput,
    ExecutableSubAgent,
    ExecutableLayer,
    ExecutableLayers,
)
from research.workflows.main_workflow.workflow_logger import WorkflowLogger
from research.workflows.main_workflow.utility.create_single_agent import create_single_agent


def build_layers_with_attaching_executable_agents(
    layers: Union[List[Any], Dict[str, Any], OrchestratorOutput],
    tools: Optional[List[Any]] = None,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    default_model_name: Optional[str] = None,
    response_schema: Optional[Any] = None,
    all_mcp_tools: Optional[List[BaseTool]] = None,
) -> ExecutableLayers:
    """
    Takes only the necessary layers data, iterates through each layer and sub-agent,
    sends the sub-agent data to create_single_agent to instantiate the executable agent,
    binds the response_schema to the final sub-agent of the last layer,
    and returns the layer-by-layer ExecutableLayers Pydantic schema containing the executable agents.
    
    Args:
        layers (Union[List[Any], Dict[str, Any], OrchestratorOutput]): The list of layers or task division data.
        tools (Optional[List[Any]], optional): Tools to bind to sub-agents.
        temperature (Optional[float], optional): Model temperature. Defaults to 0.0.
        api_key (str): OpenRouter API key for the sub-agents.
        default_model_name (Optional[str], optional): Default LLM model name if not specified in sub-agent config.
        response_schema (Optional[Any], optional): Structured response schema to bind to the last sub-agent of the last layer.
        all_mcp_tools: Available MCP tool registry; each agent receives only its named selections.
        
    Returns:
        ExecutableLayers: Layer-by-layer Pydantic model maintaining layer order and containing sub-agents with their executable agents.
    """
    fallback_model = default_model_name or "deepseek/deepseek-v4-flash"
    all_mcp_tools = all_mcp_tools or []
    if len({tool.name for tool in all_mcp_tools}) != len(all_mcp_tools):
        raise ValueError("MCP tool names must be unique.")

    # 1. Extract raw layers list
    if isinstance(layers, OrchestratorOutput):
        raw_layers = layers.layers
    elif isinstance(layers, dict):
        raw_layers = layers.get("layers", [])
    elif isinstance(layers, list):
        raw_layers = layers
    else:
        raw_layers = []

    executable_layers_list: List[ExecutableLayer] = []
    total_layers = len(raw_layers)

    # 2. Build executable agents layer by layer
    for layer_idx, layer in enumerate(raw_layers):
        if isinstance(layer, NonExecutableLayerConfig):
            layer_num = layer.layer_number
            sub_agents_list = layer.sub_agents
        elif isinstance(layer, dict):
            layer_num = layer.get("layer_number", len(executable_layers_list) + 1)
            sub_agents_list = layer.get("sub_agents", [])
        else:
            layer_num = getattr(layer, "layer_number", len(executable_layers_list) + 1)
            sub_agents_list = getattr(layer, "sub_agents", [])

        layer_executable_sub_agents: List[ExecutableSubAgent] = []
        total_sub_agents = len(sub_agents_list)

        # 3. Iterate through each sub-agent in this layer and create its executable agent
        for agent_idx, agent_data in enumerate(sub_agents_list):
            if isinstance(agent_data, NonExecutableSubAgentConfig):
                name = agent_data.name
                system_prompt = agent_data.system_prompt
                task = agent_data.task
                model_name = agent_data.model_name
                provider_name = agent_data.provider_name
                provider_slug = agent_data.provider_slug
                agent_tools = agent_data.tools
                assigned_mcp_tool_names = agent_data.mcp_tool_names
            elif isinstance(agent_data, dict):
                name = agent_data.get("name", "SubAgent")
                system_prompt = agent_data.get("system_prompt", "You are a specialized sub-agent.")
                task = agent_data.get("task", "")
                model_name = agent_data.get("model_name") or fallback_model
                provider_name = agent_data.get("provider_name")
                provider_slug = agent_data.get("provider_slug")
                agent_tools = agent_data.get("tools", [])
                assigned_mcp_tool_names = agent_data.get("mcp_tool_names", [])
            else:
                name = getattr(agent_data, "name", "SubAgent")
                system_prompt = getattr(agent_data, "system_prompt", "You are a specialized sub-agent.")
                task = getattr(agent_data, "task", "")
                model_name = getattr(agent_data, "model_name", fallback_model)
                provider_name = getattr(agent_data, "provider_name", None)
                provider_slug = getattr(agent_data, "provider_slug", None)
                agent_tools = getattr(agent_data, "tools", [])
                assigned_mcp_tool_names = getattr(agent_data, "mcp_tool_names", [])

            assigned_mcp_tools = []
            for tool_name in assigned_mcp_tool_names:
                matched_tool = None
                for mcp_tool in all_mcp_tools:
                    if mcp_tool.name == tool_name:
                        matched_tool = mcp_tool
                        break

                if matched_tool is None:
                    raise ValueError(f"Unknown MCP tool {tool_name!r} assigned to sub-agent {name!r}.")
                assigned_mcp_tools.append(matched_tool)

            # Check if this agent is the very last sub-agent in the final layer
            is_last_agent = (layer_idx == total_layers - 1) and (agent_idx == total_sub_agents - 1)
            agent_response_format = response_schema if is_last_agent else None

            # Send data directly to create_single_agent utility function with only specifically assigned tools
            built_agent = create_single_agent(
                model_name=model_name,
                system_prompt=system_prompt,
                task=task,
                name=name,
                tools=agent_tools or [],
                temperature=temperature,
                api_key=api_key,
                response_format=agent_response_format,
                assigned_mcp_tools=assigned_mcp_tools,
                provider_name=provider_name,
                provider_slug=provider_slug,
            )
            layer_executable_sub_agents.append(built_agent)

        executable_layers_list.append(ExecutableLayer(
            layer_number=layer_num,
            sub_agents=layer_executable_sub_agents
        ))

    # -------------------------------------------------------------------------
    # [LOGGING] Log generated executable layers tree
    # -------------------------------------------------------------------------
    WorkflowLogger.log_executable_layers(executable_layers_list)

    return ExecutableLayers(
        layers=executable_layers_list
    )
