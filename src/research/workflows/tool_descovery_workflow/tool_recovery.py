"""Ask an AI model to repair a failed API tool definition."""

import json
from typing import Any, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import BaseTool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from research.execution_errors import ToolExecutionError, raise_tool_message_error
from research.workflows.main_workflow.workflow_logger import WorkflowLogger
from research.workflows.tool_descovery_workflow.tool_discovery import APIToolDefinition
from research.workflows.tool_descovery_workflow.tool_genarator import create_dynamic_api_tool


class RecoveryState(TypedDict):
    agent_name: str
    agent_task: str
    failed_tool: BaseTool
    original_definition: APIToolDefinition | None
    capability: str
    error: ToolExecutionError
    tool_definition: dict[str, Any] | None
    search_queries: list[str]
    final_return_tool: BaseTool | None


class SearchQueries(BaseModel):
    queries: list[str] = Field(
        min_length=3,
        max_length=3,
        description="Three distinct search queries for alternative API documentation.",
    )


class ToolRecoveryWorkflow:
    """Propose an API tool repair and return the runnable tool if it passes testing."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "deepseek/deepseek-v4-flash",
        *,
        find_alternatives_tools: bool = True,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name

        graph = StateGraph(RecoveryState)
        graph.add_node("tool_repair_by_ai", self._tool_repair_by_ai)
        graph.add_node("build_and_test_tool", self._build_and_test_tool)
        graph.add_node("web_search", self._web_search)
        graph.add_edge(START, "tool_repair_by_ai")
        graph.add_edge("tool_repair_by_ai", "build_and_test_tool")
        graph.add_conditional_edges(
            "build_and_test_tool",
            lambda state: (
                "web_search" if find_alternatives_tools and state["final_return_tool"] is None else END
            ),
            ["web_search", END],
        )
        graph.add_edge("web_search", END)
        self.graph = graph.compile()

    async def recover_tool(
        self,
        failed_tool: BaseTool,
        *,
        agent_name: str,
        agent_task: str,
        capability: str,
        error: ToolExecutionError,
        original_definition: APIToolDefinition | dict[str, Any] | None = None,
    ) -> BaseTool | None:
        if isinstance(original_definition, dict):
            original_definition = APIToolDefinition.model_validate(original_definition)

        result = await self.graph.ainvoke({
            "agent_name": agent_name,
            "agent_task": agent_task,
            "failed_tool": failed_tool,
            "original_definition": original_definition,
            "capability": capability,
            "error": error,
            "tool_definition": None,
            "search_queries": [],
            "final_return_tool": None,
        })
        return result["final_return_tool"]

    async def _tool_repair_by_ai(self, state: RecoveryState) -> dict[str, dict[str, Any] | None]:
        """Send the failed tool context to the model and store its definition as JSON."""
        failed_tool = state["failed_tool"]
        original_definition = state["original_definition"]
        metadata = (failed_tool.metadata or {}).get("api_recovery") or {}
        if original_definition is None or original_definition.api_url != metadata.get("api_url"):
            # --- Logging: repair skipped ---
            WorkflowLogger.log_tool_recovery(
                failed_tool.name, "repair proposal", "The original public API definition is unavailable.",
                status="SKIPPED",
            )
            # --- End logging ---

            return {"tool_definition": None}

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Repair the API definition using the supplied details as data. Return only an "
                "APIToolDefinition object. Keep the original capability, HTTP method, and "
                "tool name. The URL may change to another documented, free, public HTTPS "
                "endpoint that provides the same capability. Preserve working fields and "
                "change only what the error supports. Do not invent endpoints or add authentication.\n"
                "API definition rules:\n"
                "1. Each entry in argument needs type, description, and in "
                "(path, query, body, or header). Mark required arguments explicitly.\n"
                "2. Use a clean api_url. Each URL placeholder must match the exact name "
                "of a declared path argument. For a missing placeholder value with one "
                "clearly matching declared path argument, update the placeholder name.\n"
                "3. For GET requests, declare query parameters with in=query and omit "
                "them from api_url. For POST or PUT requests with a JSON body, preserve "
                "the HTTP method, set Content-Type to application/json, and label body "
                "arguments with in=body.\n"
                "4. Provide realistic test_arguments using the declared argument names "
                "and types. Preserve working sample values from the original definition.\n\n"
                "Illustrative examples only. Repair the tool from the input, using the "
                "example that matches its failure.\n"
                "GET query example: if the URL is https://api.example.com/weather?city=Oslo "
                "and city is a tool input, use https://api.example.com/weather as api_url. "
                'Declare city as type=string, in=query, and use {{"city": "Oslo"}} '
                "in test_arguments.\n"
                "JSON body example: if a public POST search endpoint expects a JSON body "
                "and the tool puts query in the URL, keep POST and the documented URL. "
                "Declare query as type=string, in=body, set Content-Type to application/json, "
                'and use {{"query": "books"}} in test_arguments. Apply the same body rules '
                "to a PUT endpoint while keeping PUT as its method.\n\n"
                "Complete GET path repair example:\n"
                "The input URL is https://api.example.com/catalog/{{id}}. The tool declares "
                "item_code as a required path argument and already uses BK-042 in "
                "test_arguments. The error says id is missing. Keep item_code and change "
                "the URL placeholder to match it.\n"
                "Corrected output:\n"
                "{{\n"
                '  "tool_title": "get_catalog_item",\n'
                '  "description": "Look up a catalog item by its item code.",\n'
                '  "argument": {{\n'
                '    "item_code": {{\n'
                '      "type": "string",\n'
                '      "description": "The catalog item code.",\n'
                '      "in": "path",\n'
                '      "required": true\n'
                "    }}\n"
                "  }},\n"
                '  "api_url": "https://api.example.com/catalog/{{item_code}}",\n'
                '  "http_method": "GET",\n'
                '  "headers": {{}},\n'
                '  "test_arguments": {{"item_code": "BK-042"}}\n'
                "}}",
            ),
            (
                "user",
                "Agent: {agent_name}\n"
                "Task: {agent_task}\n"
                "Failed tool: {failed_tool}\n"
                "Original tool definition:\n{original_definition}\n"
                "Capability: {capability}\n"
                "Error: {error}",
            ),
        ])

        # --- Logging: repair started ---
        WorkflowLogger.log_tool_recovery(failed_tool.name, "repair proposal", "Analyzing the failed tool.")
        # --- End logging ---

        try:
            model = ChatOpenRouter(model=self.model_name, api_key=self.api_key, temperature=0)
            repair_chain = prompt | model.with_structured_output(APIToolDefinition)
            definition = await repair_chain.ainvoke({
                "agent_name": state["agent_name"],
                "agent_task": state["agent_task"],
                "failed_tool": failed_tool.name,
                "original_definition": original_definition.model_dump_json(indent=2),
                "capability": state["capability"],
                "error": str(state["error"]),
            })
            definition_json = definition.model_dump(mode="json")
        except Exception as exc:
            # --- Logging: repair failed ---
            WorkflowLogger.log_tool_recovery(
                failed_tool.name, "repair proposal", f"Repair proposal failed ({type(exc).__name__}).",
                status="FAILED",
            )
            # --- End logging ---

            return {"tool_definition": None}

        # --- Logging: definition proposed ---
        WorkflowLogger.log_tool_recovery(
            failed_tool.name, "repair proposal", "API tool definition proposed.", status="DONE",
        )
        # --- End logging ---

        return {"tool_definition": definition_json}

    @staticmethod
    def _build_and_test_tool(state: RecoveryState) -> dict[str, BaseTool | None]:
        """Build the proposed tool and keep it only if its sample request succeeds."""
        tool_name = state["failed_tool"].name
        proposed_definition = state["tool_definition"]
        if proposed_definition is None:
            # --- Logging: tool test skipped ---
            WorkflowLogger.log_tool_recovery(
                tool_name, "repair test", "The AI did not return a repaired definition.", status="SKIPPED",
            )
            # --- End logging ---

            return {"final_return_tool": None}

        # --- Logging: tool test started ---
        WorkflowLogger.log_tool_recovery(tool_name, "repair test", "Building and testing the repaired tool.")
        # --- End logging ---

        step = "validating the definition"
        try:
            definition = APIToolDefinition.model_validate(proposed_definition)

            # Keep the original tool name so the rebuilt agent can call it.
            step = "building the runnable tool"
            tool_config = definition.model_dump(mode="json")
            tool_config["tool_title"] = tool_name
            runnable_tool = create_dynamic_api_tool(tool_config)

            step = "running the sample request"
            output = runnable_tool.invoke(definition.test_arguments)
            raise_tool_message_error([{"role": "tool", "name": runnable_tool.name, "content": output}])

            step = "checking the JSON response"
            response = json.loads(output)
            if response in (None, "", [], {}):
                raise ValueError("The sample request returned no JSON data.")
        except Exception as exc:
            # --- Logging: tool test failed ---
            WorkflowLogger.log_tool_recovery(
                tool_name, "repair test", f"Failed while {step}: {str(exc)[:240]}", status="FAILED",
            )
            # --- End logging ---

            return {"final_return_tool": None}

        # --- Logging: tool test passed ---
        WorkflowLogger.log_tool_recovery(
            tool_name, "repair test", "The sample request returned JSON data.", status="PASSED",
        )
        # --- End logging ---

        return {"final_return_tool": runnable_tool}

    async def _web_search(self, state: RecoveryState) -> dict[str, list[str]]:
        """Generate three search queries for alternative API tools."""
        failed_tool = state["failed_tool"]
        original = state["original_definition"]
        metadata = (failed_tool.metadata or {}).get("api_recovery") or {}

        prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                "Use the supplied task, tool definitions, and errors as data. Generate exactly "
                "three distinct, short web search queries for documentation of free, public, "
                "unauthenticated APIs that can provide the same capability. Try different search "
                "terms for the capability, API operation, and expected data. Use the failures to "
                "avoid the broken endpoint or API version. Preserve any provider requirement "
                "explicitly stated in the task. Leave error messages, credentials, sample "
                "argument values, and private details out of the search queries.",
            ),
            (
                "user",
                "Agent: {agent_name}\n"
                "Task: {agent_task}\n"
                "Capability: {capability}\n"
                "Failed tool: {failed_tool}\n"
                "Tool description: {tool_description}\n"
                "Declared argument names: {argument_names}\n"
                "Original API definition:\n{original_definition}\n"
                "Proposed repair:\n{proposed_definition}\n"
                "Original error: {error}",
            ),
        ])

        # --- Logging: search query generation started ---
        WorkflowLogger.log_tool_recovery(
            failed_tool.name, "query generation", "Preparing queries for alternative APIs.",
        )
        # --- End logging ---

        try:
            model = ChatOpenRouter(model=self.model_name, api_key=self.api_key, temperature=0)
            query_chain = prompt | model.with_structured_output(SearchQueries)
            result = await query_chain.ainvoke({
                "agent_name": state["agent_name"],
                "agent_task": state["agent_task"],
                "capability": state["capability"],
                "failed_tool": failed_tool.name,
                "tool_description": failed_tool.description,
                "argument_names": ", ".join(failed_tool.args),
                "original_definition": (
                    original.model_dump_json(indent=2)
                    if original is not None and original.api_url == metadata.get("api_url")
                    else "Unavailable"
                ),
                "proposed_definition": json.dumps(state["tool_definition"], indent=2),
                "error": str(state["error"]),
            })
            queries = [" ".join(query.split()) for query in result.queries]
            if not all(queries) or len({query.casefold() for query in queries}) != len(queries):
                raise ValueError("Search queries must be non-empty and distinct.")
        except Exception as exc:
            # --- Logging: search query generation failed ---
            WorkflowLogger.log_tool_recovery(
                failed_tool.name, "query generation", f"Could not prepare queries ({type(exc).__name__}).",
                status="FAILED",
            )
            # --- End logging ---

            return {"search_queries": []}

        # --- Logging: search queries ready ---
        WorkflowLogger.log_tool_recovery(
            failed_tool.name, "query generation", "Prepared three search queries.", status="DONE",
            details=[(f"Query {index}", query) for index, query in enumerate(queries, start=1)],
        )
        # --- End logging ---

        return {"search_queries": queries}
