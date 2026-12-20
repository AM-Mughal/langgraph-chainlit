import json
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.types import interrupt, Command
import chainlit as cl

from stream import run_stream

def wrap_sensitive_tool(tool: BaseTool) -> StructuredTool:
    async def wrapped_tool(**kwargs):

        user_input = interrupt({
            "name": tool.name,
            "args": kwargs
        })

        if user_input.lower().strip() == "n":
            return "Permission denied by user."

        return await tool.ainvoke(kwargs)

    return StructuredTool.from_function(
        coroutine=wrapped_tool,
        name=tool.name,
        description=tool.description,
        args_schema=tool.args_schema
    )

async def _ask_for_approval(t: dict) -> str:
    response = await cl.AskActionMessage(
                content=f"Approval Required for {t['name']}\nArgs:\n{json.dumps(t['args'], indent=2)}",
                actions=[
                    cl.Action(name="approve", payload={}, label="Approve"),
                    cl.Action(name="deny", payload={}, label="Deny")
                ],
                timeout=100
            ).send()
    
    return "y" if response and response.get("name") == "approve" else "n"

async def handle_interrupts(workflow, config, tool_args: dict[str, dict]):
    snapshot = await workflow.aget_state(config)

    while snapshot.interrupts:
        answers = {}
        for tool in snapshot.interrupts:
            answers[tool.id] = await _ask_for_approval(tool.value)

        await run_stream(input_=Command(resume=answers), workflow=workflow, config=config, tool_args=tool_args)
        snapshot = await workflow.aget_state(config)
            