import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class State(TypedDict):
    plain: list                                  # בלי reducer: החלפה
    accumulated: Annotated[list, operator.add]   # עם reducer: חיבור


def node_a(state: State) -> dict:
    return {"plain": ["a"], "accumulated": ["a"]}


def node_b(state: State) -> dict:
    print("  node_b רואה:", state)
    return {"plain": ["b"], "accumulated": ["b"]}


builder = StateGraph(State)
builder.add_node("a", node_a)
builder.add_node("b", node_b)
builder.add_edge(START, "a")
builder.add_edge("a", "b")
builder.add_edge("b", END)
graph = builder.compile()

print("ריצה 1:")
print("  תוצאה:", graph.invoke({"plain": [], "accumulated": []}))

print("ריצה 2 (אותו graph, התחלה ריקה):")
print("  תוצאה:", graph.invoke({"plain": [], "accumulated": []}))
