import json
import chainlit as cl
from chainlit.utils import utc_now
from chainlit.context import local_steps
from langchain_core.messages import AIMessageChunk, AIMessage, ToolMessage

async def run_stream(input_, workflow, config, tool_args: dict[str, dict]):
    thinking = None
    msg = None

    async for mode, block in workflow.astream(input_, config=config, stream_mode=["messages", "updates"]):

        if mode == "messages":

            chunk, metadata = block

            if metadata["langgraph_node"] == "chat_node" and isinstance(chunk, AIMessageChunk):

                if chunk.chunk_position == "last":
                    continue

                if isinstance(chunk.content, list) and chunk.content:
                    for item in chunk.content_blocks:
                        if item.get("type") == "reasoning" and item.get("reasoning"):
                            if thinking is None:
                                previous_steps = local_steps.get() or []
                                parent_id = previous_steps[-1].id if previous_steps else None
                                thinking = cl.Step(name="Thinking", type="tool", parent_id=parent_id)
                                thinking.start = utc_now()
                            await thinking.stream_token(item.get("reasoning"))
                            
                        elif item.get("type") == "text" and item.get("text"):
                            if thinking is not None:
                                thinking.end = utc_now()
                                await thinking.send()
                                thinking = None
                            if msg is None:
                                msg = cl.Message(content="", created_at=utc_now())
                            await msg.stream_token(item.get("text", ""))

        if mode == "updates":

            for node_name, state_messages in block.items():

                if not isinstance(state_messages, dict) or "messages" not in state_messages:
                    continue

                if node_name == "chat_node":

                    if thinking is not None:
                        thinking.end = utc_now()
                        await thinking.send()
                        thinking = None

                    if msg is not None:
                        await msg.send()
                        msg = None

                    messages = state_messages.get("messages", [])

                    for m in messages:
                        if isinstance(m, AIMessage) and m.tool_calls:
                            for tc in m.tool_calls:
                                tool_args[tc["id"]] = tc["args"]

                if node_name == "tools":

                    messages = state_messages.get("messages", [])

                    for m in messages:
                        if isinstance(m, ToolMessage):
                            #async with cl.Step(name="tool", type="tool") as step:
                            # Fix: name=m.name
                            async with cl.Step(name=m.name, type="tool") as step:
                                args = tool_args.pop(m.tool_call_id, None)
                                step.input = json.dumps(args, indent=2) if args else ""
                                step.output = str(m.content)[:300]

    if thinking is not None:
        thinking.end = utc_now()
        await thinking.send()
        thinking = None
    if msg is not None:
        await msg.send()
        # Bug: send = None
        msg = None

            





