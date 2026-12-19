import chainlit as cl
from graph import workflow

@cl.on_message
async def on_message():
    prompt = "hello, how are you dear?"

    response = await workflow.ainvoke({"messages": [prompt]})
    reply = response["messages"][-1].text

    await cl.Message(content=reply).send()
