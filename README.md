# Self Evolving Workflow (`self-evolving-workflow`)

Autonomous AI Tool Discovery and Research Agent Workflow Library.

## Features

- **Dynamic Tool Discovery**: Autonomous agent that searches a vector database or the web to locate or generate executable API tools for complex tasks.
- **Hierarchical Layered Agent Execution**: Multi-agent orchestration layer that decomposes complex problems into parallel sub-agents across execution stages.
- **Decoupled Architecture**: Can run against any compatible Tool Database API or standalone.

## Installation

### Local / Development Mode
In your backend application's environment:
```bash
# If using uv:
uv pip install -e ../research

# Or using standard pip:
pip install -e ../research
```

### Production / From PyPI (When Published)
```bash
pip install self-evolving-workflow
```

## Quick Start

Pass the OpenRouter API key and all three model names and temperatures directly
to `Research.configure()`.

```python
from research import Research

# Initialize and configure the research agent
researcher = Research()
researcher.configure(
    openRouterAPIKey="your-openrouter-key",
    toolDiscoveryModel="deepseek/deepseek-v4-flash",
    toolDiscoveryModelTemperature=0.8,
    mainWorkflowModel="deepseek/deepseek-v4-flash",
    mainWorkflowModelTemperature=0.0,
    errorCorrectionModel="deepseek/deepseek-v4-flash",
    errorCorrectionModelTemperature=0.2,
    toolDbBaseUrl="http://127.0.0.1:8000/api/v1",
    projectApiKey="your-project-api-key"
)
```

## MCP URL supplied by your backend

Pass the separate MCP server's URL along with your workflow configuration. The package
discovers and converts its tools internally before creating the orchestrator:

```python
from research import Research


async def run_research(query, openrouter_key):
    researcher = Research()
    researcher.configure(
        openRouterAPIKey=openrouter_key,
        toolDiscoveryModel="deepseek/deepseek-v4-flash",
        toolDiscoveryModelTemperature=0.8,
        mainWorkflowModel="deepseek/deepseek-v4-flash",
        mainWorkflowModelTemperature=0.0,
        errorCorrectionModel="deepseek/deepseek-v4-flash",
        errorCorrectionModelTemperature=0.2,
        mcp_server_url="http://127.0.0.1:8001/mcp",
    )
    return await researcher.run(query)
```

The MCP adapter is a dependency of this package. `configure()` stores the URL;
`run()` automatically awaits `initialize()` to load `researcher.all_mcp_tools`
and build the main agent. To prepare the agent without running a query, call
`await researcher.initialize()` after configuring it. Initialization is reused
on subsequent runs; calling `configure()` resets it.

`researcher.all_mcp_tools` is copied into
`researcher.main_workflow.all_mcp_tools` as a callable registry. The main orchestrator
calls `extract_mcp_tools` to read names, descriptions, and input schemas, then
assigns selected names in each sub-agent configuration's separate `mcp_tool_names`
list. It cannot execute the remote MCP tools itself. API definitions discovered
through `tool_discovery_workflow` stay in the sub-agent's `tools` list.
The layer builder resolves MCP names against the registry; `create_single_agent`
combines these callable MCP tools with converted API tools in one agent executor.
Unknown MCP names and duplicate tool names are rejected before execution.
Omit `mcp_server_url` to preserve the original workflow. Tool names must be unique.

## Environment Variables

Pass the project API key issued by the backend through `Research.configure(projectApiKey=...)`.
The package does not read project API keys from environment variables or `.env` files.

You can configure defaults via a `.env` file:
```ini
TOOL_DB_BASE_URL=http://127.0.0.1:8000/api/v1
EMBEDDING_MODEL=voyageai/voyage-4-lite
```

## Error classification

Failed sub-agents are classified using `typesafe/jev-1.14` through OpenRouter's
[System One API](https://openrouter.ai/docs/guides/community/typesafe-sdk).
`ErrorCorrectionSubAgent` passes the configured OpenRouter key, base URL, and
Jev model to `ErrorClassifier`, which initializes the `TypeSafeClassifier` client.
`start_fix()` passes the error, failed agent name, task, and model to `run_classifier()`.
`run_classifier()` calls `ainvoke()` with that context and a `Choice` question,
then returns a dictionary with `category`, `confidence`, and all four `probabilities`.
The model is hardcoded in [`error_correction_sub_agent.py`](src/research/workflows/main_workflow/error_correction_agent/error_correction_sub_agent.py).
The four categories are `model`, `infrastructure`, `tool`, and `structured_output`.
`ErrorCorrectionSubAgent` also creates `ErrorCorrectionAgent` during initialization
and leaves it idle. `start_fix()` logs the category with the highest probability
and its confidence. For a `model` error, `start_fix()` tries to create a replacement
directly with `openai/gpt-4.1-mini`. The replacement keeps the original task,
system prompt, tools, and response schema. It uses a temperature of `0.2` when
the original temperature is unavailable. In the model-error branch, `start_fix()`
calls `run_single_agent()` with the same task and prior-layer context until an
attempt succeeds or `MAX_EXECUTION_ATTEMPTS` is reached. The default limit is
three total executions per sub-agent, including the original run. Only the
final result is checkpointed. `start_fix()` returns the classification for
other error categories, when the fallback was already the failed model, or when
replacement creation fails. If classification fails, it returns `None`.

## Publishing to PyPI

When ready to publish:
```bash
# 1. Build the distribution package
uv build
# or: python -m build

# 2. Upload to PyPI
twine upload dist/*
```
