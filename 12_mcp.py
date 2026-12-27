
import asyncio
import os
from pathlib import Path
from typing import TypedDict, Annotated

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import StateGraph, START
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition


load_dotenv(Path(__file__).resolve().with_name(".env"))

MODEL_NAME = "openai/gpt-oss-20b"
DEFAULT_MCP_SERVER_URL = "https://splendid-gold-dingo.fastmcp.app/mcp"


# Define state
class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


# Build LangGraph
async def build_graph():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to the project .env file or environment."
        )

    mcp_server_url = os.getenv("MCP_SERVER_URL", DEFAULT_MCP_SERVER_URL).strip()
    if not mcp_server_url:
        raise RuntimeError("MCP_SERVER_URL cannot be empty.")

    llm = ChatGroq(
        model=MODEL_NAME,
        temperature=0,
        api_key=api_key,
    )
    client = MultiServerMCPClient(
        {
            "expense": {
                "transport": "streamable_http",
                "url": mcp_server_url,
            }
        }
    )

    tools = await client.get_tools()
    if not tools:
        raise RuntimeError(
            f"The MCP server at {mcp_server_url} did not provide any tools."
        )

    print("\nAvailable MCP Tools:")
    for tool in tools:
        print(f"- {tool.name}: {tool.description}")

    # Bind tools to LLM
    llm_with_tools = llm.bind_tools(tools)

    # Chat node
    async def chat_node(state: ChatState) -> dict[str, list[BaseMessage]]:
        response = await llm_with_tools.ainvoke(state["messages"])
        return {"messages": [response]}

    # Tool execution node
    tool_node = ToolNode(tools)

    # Create graph
    graph = StateGraph(ChatState)

    graph.add_node("chat_node", chat_node)
    graph.add_node("tools", tool_node)

    # Define graph edges
    graph.add_edge(START, "chat_node")

    graph.add_conditional_edges(
        "chat_node",
        tools_condition
    )

    graph.add_edge("tools", "chat_node")

    # Compile graph
    chatbot = graph.compile()

    return chatbot


# Main function
async def main():

    chatbot = await build_graph()

    result = await chatbot.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Give me all my expenses for November, from 1 November to 30 November."
                )
            ]
        }
    )

    print("\nFinal Response:")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(main())
