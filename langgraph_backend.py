from pathlib import Path
from langgraph.graph import StateGraph, START, END
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))

SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are Saarthi AI, a helpful and intelligent personal assistant. "
        "When greeted or asked who you are, say that you are Saarthi AI, your assistant. "
        "Never state or imply that you are ChatGPT, OpenAI, or any other AI brand or model."
    )
)

llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

def chat_node(state: ChatState):
    messages = [SYSTEM_PROMPT, *state['messages']]
    response = llm.invoke(messages)
    return {"messages": [response]}

# Checkpointer
checkpointer = InMemorySaver()

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)