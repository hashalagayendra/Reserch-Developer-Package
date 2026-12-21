from typing import List, Dict, Any, Literal, Union, Optional
from pydantic import BaseModel, Field, ConfigDict
from research.workflows.tool_descovery_workflow.tool_discovery import APIToolDefinition


# --- 1. PLANNING PHASE SCHEMAS ---
class NonExecutableSubAgentConfig(BaseModel):
    name: str = Field(description="Name of the sub-agent")
    system_prompt: str = Field(description="System prompt defining the role, instructions, and persona of this sub-agent")
    task: str = Field(description="The specific sub-task assigned to this agent")
    model_name: Literal["deepseek/deepseek-v4-flash"] = Field(description="The OpenRouter model ID for this sub-agent")
    provider_name: Literal["DeepInfra"] = Field(description="The display name of the OpenRouter inference provider")
    provider_slug: Literal["deepinfra"] = Field(description="The OpenRouter provider slug used for request routing")
    tools: List[APIToolDefinition] = Field(
        default_factory=list,
        description="List of specific API tools (APIToolDefinition) assigned to this sub-agent to accomplish its task"
    )
    mcp_tool_names: List[str] = Field(
        default_factory=list,
        description="Exact MCP tool names selected from extract_mcp_tools for this sub-agent"
    )


class NonExecutableLayerConfig(BaseModel):
    layer_number: int = Field(description="The sequential execution layer number (e.g. 1, 2, 3...)")
    sub_agents: List[NonExecutableSubAgentConfig] = Field(description="List of sub-agents that run in parallel within this layer")


class OrchestratorOutput(BaseModel):
    layers: List[NonExecutableLayerConfig] = Field(description="Ordered list of execution layers to run sequentially, where all sub-agents within each layer run in parallel")


# --- 2. INSTANTIATION / EXECUTABLE AGENT & LAYER SCHEMAS ---
class ExecutableSubAgent(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(description="Name of the sub-agent")
    system_prompt: str = Field(description="System prompt defining the persona and instructions")
    task: str = Field(description="The specific task assigned to this agent")
    model_name: str = Field(description="The LLM model name used for this sub-agent")
    provider_name: Optional[str] = Field(default=None, description="Selected OpenRouter provider display name")
    provider_slug: Optional[str] = Field(default=None, description="Selected OpenRouter provider routing slug")
    llm: Optional[Any] = Field(default=None, description="Initialized LLM model instance (e.g. ChatOpenRouter)")
    tools: Optional[List[Any]] = Field(default_factory=list, description="List of tools bound to this agent")
    api_tool_definitions: Dict[str, APIToolDefinition] = Field(
        default_factory=dict,
        exclude=True,
        description="Original API definitions keyed by the bound tool name.",
    )
    executor: Optional[Any] = Field(default=None, description="Compiled executable React agent executor (LangGraph)")
    response_format: Optional[Any] = Field(default=None, description="Optional structured response schema bound to this agent")


class ExecutableLayer(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    layer_number: int = Field(description="The sequential execution layer number (e.g. 1, 2, 3...)")
    sub_agents: List[ExecutableSubAgent] = Field(default_factory=list, description="List of executable sub-agents that run in parallel within this layer")


class ExecutableLayers(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    layers: List[ExecutableLayer] = Field(default_factory=list, description="Ordered list of executable layers")


# --- 3. EXECUTION RESULT & CHECKPOINT SCHEMAS ---
class SubAgentExecutionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str = Field(description="Name of the sub-agent")
    task: str = Field(description="Task assigned to the sub-agent")
    status: str = Field(description="Execution status ('success' or 'error')")
    response: str = Field(default="", description="The output text response from the sub-agent")
    structured_response: Optional[Any] = Field(default=None, description="Structured output object or dict if response_format was bound")
    messages: List[Any] = Field(default_factory=list, description="Raw message history from the agent execution")
    error: Optional[str] = Field(default=None, description="Error message if execution failed")


class LayerExecutionResult(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    layer_number: int = Field(description="Execution layer number")
    sub_agent_results: List[SubAgentExecutionResult] = Field(default_factory=list, description="Results of each parallel sub-agent in this layer")
    layer_summary: str = Field(description="Formatted summary of this layer's outputs")


class ExecutionSummary(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    execution_history: List[LayerExecutionResult] = Field(default_factory=list, description="Ordered history of layer executions")
    accumulated_context: str = Field(default="", description="Full accumulated context passed through layers")
    final_response: str = Field(default="", description="Final response generated by the last layer")
    structured_output: Optional[Any] = Field(default=None, description="Final structured response from the last sub-agent conforming to the configured schema")
    total_layers_executed: int = Field(default=0, description="Total number of layers executed")


class AgentCheckpoint(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    agent: str = Field(description="Name of the sub-agent")
    status: str = Field(description="Execution status ('Success' or 'Error: <details>')")
    task: str = Field(description="Task assigned to the sub-agent")
    tools: List[str] = Field(default_factory=list, description="List of API tool names invoked by the agent")
    output: str = Field(description="Output text response generated by the sub-agent")


class CheckpointDetails(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    layer_number: Optional[int] = Field(default=None, description="Sequential layer execution number")
    agents: List[AgentCheckpoint] = Field(
        default_factory=list,
        description="List of sub-agent checkpoints executed in this layer"
    )
