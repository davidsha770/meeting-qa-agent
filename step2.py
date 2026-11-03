import ast
import operator
from pathlib import Path
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

load_dotenv()

MEETINGS = Path(__file__).with_name("meetings.txt").read_text(encoding="utf-8").splitlines()

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


@tool
def search_meetings(keywords: str) -> str:
    """Search the meetings file (written in English). Pass space-separated keywords;
    returns every line that contains at least one of them."""
    words = keywords.lower().split()
    hits = [line for line in MEETINGS if any(w in line.lower() for w in words)]
    return "\n".join(hits) or "no matches"


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval(node.left), _eval(node.right))
    raise ValueError("unsupported expression")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression with + - * / and numbers."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return f"error: {e}"


tools = [search_meetings, calculator]
llm = ChatOpenAI(model="gpt-4o-mini").bind_tools(tools)


class State(TypedDict):
    messages: Annotated[list, add_messages]

SYSTEM = ("You answer questions about a meetings file using the tools. "
          "Always search the file before answering; never ask the user for data that may be in the file. "
          "The file is in English, so search with English keywords.")

def agent1(state: State) -> dict:
    return {"messages": [llm.invoke([("system", SYSTEM)] + state["messages"])]}

def agent2(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}


builder1 = StateGraph(State)
builder1.add_node("agent", agent1)
builder1.add_node("tools", ToolNode(tools))
builder1.add_edge(START, "agent")
builder1.add_conditional_edges("agent", tools_condition)
builder1.add_edge("tools", "agent")
graph1 = builder1.compile()

builder2 = StateGraph(State)
builder2.add_node("agent", agent2)
builder2.add_node("tools", ToolNode(tools))
builder2.add_edge(START, "agent")
builder2.add_conditional_edges("agent", tools_condition)
builder2.add_edge("tools", "agent")
graph2 = builder2.compile()


if __name__ == "__main__":
    question = "מה תקציב רבעון 2, וכמה זה יוצא לחודש?"
    for label, graph in [("with system", graph1), ("without system", graph2)]:
        used_tool = 0
        for _ in range(5):
            result = graph.invoke({"messages": [("user", question)]})
            if any(m.type == "tool" for m in result["messages"]):
                used_tool += 1
        print(f"{label}: tool used in {used_tool}/5 runs")
