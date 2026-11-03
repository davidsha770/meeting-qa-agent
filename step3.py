import operator
import re
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from step2 import MEETINGS, SYSTEM, llm, tools

MAX_RETRIES = 2
SYSTEM3 = (SYSTEM + " Write names and numbers exactly as they appear in the file (names in English letters)."
           " Before calling search_meetings, translate the user's question to English and use only English keywords"
           " (e.g. 'budget meeting' for 'פגישת תקציב'); never search with Hebrew words.")


class State(TypedDict):
    messages: Annotated[list, add_messages]
    attempts: Annotated[int, operator.add]
    verified: bool


def agent(state: State) -> dict:
    return {"messages": [llm.invoke([("system", SYSTEM3)] + state["messages"])]}


def numbers_in(text: str) -> set[float]:
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


NOT_NAMES = {"Quarter", "January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December", "Monday", "Tuesday", "Wednesday",
             "Thursday", "Friday", "Saturday", "Sunday"}


def names_in(text: str) -> set[str]:
    # המילה הראשונה בכל משפט מתחילה באות גדולה בגלל הדקדוק ולא בגלל שהיא שם, לכן מדלגים עליה
    names = set()
    for sentence in re.split(r"(?<=[.!?:])\s+|\n", text):
        names |= set(re.findall(r"\b[A-Z][a-z]+\b", " ".join(sentence.split()[1:])))
    return names - NOT_NAMES


def verify(state: State) -> dict:
    messages = state["messages"]
    answer = messages[-1].content
    # מותר להסתמך על: הקובץ, תוצאות הכלים, והשאלה המקורית (לא הערות התיקון שלנו)
    allowed = "\n".join(MEETINGS + [messages[0].content] + [m.content for m in messages if m.type == "tool"])
    allowed_numbers = numbers_in(allowed)

    missing = [f"{n:g}" for n in numbers_in(answer) if n not in allowed_numbers]
    missing += [w for w in names_in(answer) if w.lower() not in allowed.lower()]
    if not missing:
        return {"verified": True}

    note = (f"Verification failed: {', '.join(missing)} not found in the file or tool results. "
            "Fix your answer using only facts from the file, or say the information is not in the file.")
    return {"verified": False, "attempts": 1, "messages": [("user", note)]}


def after_agent(state: State) -> str:
    return "tools" if state["messages"][-1].tool_calls else "verify"


def after_verify(state: State) -> str:
    if state["verified"] or state["attempts"] > MAX_RETRIES:
        return END
    return "agent"


builder = StateGraph(State)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))
builder.add_node("verify", verify)
builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", after_agent, ["tools", "verify"])
builder.add_edge("tools", "agent")
builder.add_conditional_edges("verify", after_verify, ["agent", END])
graph = builder.compile()


if __name__ == "__main__":
    questions = ["מי השתתף בפגישת התקציב?", "מה תקציב רבעון 2, וכמה זה יוצא לחודש?", "מה תקציב רבעון 3?", "מה היה הסכום שהוסכם עם Acme?"]
    for q in questions:
        result = graph.invoke({"messages": [("user", q)], "attempts": 0, "verified": False})
        print(f"\n=== {q}")
        for m in result["messages"][1:]:
            calls = [c["name"] for c in getattr(m, "tool_calls", [])]
            print(f"  [{m.type}] {calls or ''} {m.content[:110]!r}")
        print(f"  -> verified={result['verified']}, failed_checks={result['attempts']}")
