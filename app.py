import asyncio
from datetime import datetime, timezone
import os
import sys

from dotenv import load_dotenv
import chainlit as cl
from chainlit.data.sql_alchemy import SQLAlchemyDataLayer
from chainlit.types import ThreadDict
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from graph import create_workflow
from interrupts import handle_interrupts
from stream import run_stream

# Load .env variables
load_dotenv()

if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


pool: AsyncConnectionPool | None = None
workflow = None

@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if (username, password) == ("admin", "admin"):
        return cl.User(identifier="admin", metadata={"role": "admin"})
    return None

class FixedSQLAlchemyDataLayer(SQLAlchemyDataLayer):
    async def get_current_timestamp(self) -> str:
        return datetime.now(timezone.utc).replace(tzinfo=None).isoformat() + "Z"

@cl.data_layer
def data_layer():
    # Fix: DDATABASE_URL -> DATABASE_URL
    asyncpg_url = os.environ["DATABASE_URL"].replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )
    #return SQLAlchemyDataLayer(conninfo=asyncpg_url)
    return FixedSQLAlchemyDataLayer(conninfo=asyncpg_url)

@cl.on_app_startup
async def on_startup():
    global pool, workflow
    pool = AsyncConnectionPool(
        # Fix: DDATABASE_URL -> DATABASE_URL
        conninfo=os.environ["DATABASE_URL"],
        min_size=2,
        max_size=5,
        open=False,
        kwargs={
            "autocommit": True,
            "row_factory": dict_row,
            "prepare_threshold": 0
        }
    )

    await pool.open()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    workflow = await create_workflow(checkpointer)

@cl.on_app_shutdown
async def on_shutdown():
    if pool:
        await pool.close()

@cl.on_chat_start
async def on_start():
    thread_id = cl.context.session.thread_id
    config = {"configurable": {"thread_id": thread_id}}
    cl.user_session.set("config", config)
    print("THREAD ID:", thread_id)

@cl.on_chat_resume
async def on_resume(thread: ThreadDict):
    thread_id = thread["id"]
    config = {"configurable": {"thread_id": thread_id}}
    cl.user_session.set("config", config)
     
@cl.on_message
async def on_message(message: cl.Message):
    config = cl.user_session.get("config")
    tool_args: dict[str, dict] = {}
    await run_stream(
        input_={"messages": [HumanMessage(content=message.content)]},
        workflow=workflow,
        config=config,
        tool_args=tool_args
    )

    await handle_interrupts(workflow, config, tool_args)
