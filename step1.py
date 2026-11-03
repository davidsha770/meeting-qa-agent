from typing import Annotated, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
import operator
from dotenv import load_dotenv
load_dotenv()

llm = ChatOpenAI(model="gpt-4o-mini")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    calls: Annotated[int, operator.add]


def agent(state: State) -> dict:
    reply = llm.invoke(state["messages"])
    return {"messages": [reply], "calls": 1}

def upper(state: State) -> dict:
    return {"messages": [state["messages"][-1].content.upper()], "calls": 0}


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("shout", upper)
builder.add_edge(START, "agent")
# builder.add_edge("agent", "shout")
builder.add_edge("agent", END)
graph = builder.compile()


if __name__ == "__main__":
    questions = ["מה בירת ישראל?", "כמה תושבים יש בה?", "מה השכונה הכי צפופה בעיר?"]
    messages = []
    calls = 0
    for question in questions:
        messages.append(("user", f"{question} answer in English"))
        result = graph.invoke({"messages": messages, "calls": calls})
        messages = result["messages"]
        calls = result["calls"]
        print(f"human: {question}")
        print(f"ai: {messages[-1].content}")
        print(f"calls: {calls}")

    print(graph.get_graph().draw_mermaid())

