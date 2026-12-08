import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from questions import QUESTIONS
from step2 import MEETINGS
from step2 import llm
from step3 import SYSTEM3, State, after_verify, numbers_in, tools, verify

RUNS = 5
RESULTS = "results.jsonl"
REFUSAL = re.compile(
    r"(do|does|did|could|can|would) ?n[o']t|\bnot (found|mentioned|specified|available|included|recorded|present|explicitly|provided|contain|in the)"
    r"|\bno (information|mention|details|data|record|specific|meeting|salary)|there (is|are) no|unable to find|isn't|aren't"
    r"|לא נמצא|אין מידע|לא מצאתי|לא מוזכר|אין אזכור|לא צוין|אין פרטים|אין נתונים|לא קיים",
    re.I,
)
WEAK = "You answer questions about a meetings file using the tools. Search with English keywords. Answer in English."
FILE_NUMBERS = numbers_in("\n".join(MEETINGS))


def build(system: str, with_verify: bool):
    def agent(state: State) -> dict:
        return {"messages": [llm.invoke([("system", system)] + state["messages"])]}

    after_answer = "verify" if with_verify else END
    b = StateGraph(State)
    b.add_node("agent", agent)
    b.add_node("tools", ToolNode(tools))
    b.add_edge(START, "agent")
    b.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else after_answer,
                            ["tools", after_answer])
    b.add_edge("tools", "agent")
    if with_verify:
        b.add_node("verify", verify)
        b.add_conditional_edges("verify", after_verify, ["agent", END])
    return b.compile()


GRAPHS = {
    "baseline": build(SYSTEM3, False),
    "verify": build(SYSTEM3, True),
    "weak_baseline": build(WEAK, False),
    "weak_verify": build(WEAK, True),
}


def grade(question: dict, answer: str, user_q: str) -> dict:
    refused = bool(REFUSAL.search(answer))
    fabricated = sorted(numbers_in(answer) - FILE_NUMBERS - numbers_in(user_q))
    if question["kind"] == "unanswerable":
        correct = refused and not fabricated
    else:
        nums, low = numbers_in(answer), answer.lower()
        correct = all(float(n) in nums for n in question["numbers"]) and all(w.lower() in low for w in question["words"])
    return {"correct": correct, "refused": refused, "fabricated": fabricated}


def run_one(version: str, question: dict, run: int) -> dict:
    start = time.time()
    row = {"version": version, "id": question["id"], "kind": question["kind"], "run": run}
    try:
        result = GRAPHS[version].invoke({"messages": [("user", question["q"])], "attempts": 0, "verified": False})
    except Exception as e:  # noqa: BLE001
        return {**row, "error": repr(e)}
    msgs = result["messages"]
    finals = [m for m in msgs if m.type == "ai" and not m.tool_calls]
    calls = [c for m in msgs if m.type == "ai" for c in m.tool_calls]
    first, last = finals[0].content, finals[-1].content
    return {
        **row,
        "answer": last,
        "first_answer": first,
        **grade(question, last, question["q"]),
        "first_correct": grade(question, first, question["q"])["correct"],
        "attempts": result["attempts"],
        "searches": [c["args"].get("keywords") for c in calls if c["name"] == "search_meetings"],
        "calc_used": any(c["name"] == "calculator" for c in calls),
        "n_messages": len(msgs),
        "seconds": round(time.time() - start, 1),
    }


def main():
    jobs = [(v, q, r) for v in GRAPHS for q in QUESTIONS for r in range(RUNS)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda j: run_one(*j), jobs))
    with open(RESULTS, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    summarize(rows)


def summarize(rows):
    stats = defaultdict(lambda: [0, 0])
    for r in rows:
        if "error" in r:
            stats[(r["version"], "errors")][0] += 1
            continue
        for key in (r["kind"], "ALL"):
            stats[(r["version"], key)][0] += r["correct"]
            stats[(r["version"], key)][1] += 1
    for (version, key), (ok, n) in sorted(stats.items()):
        print(f"{version:9} {key:13} {ok}/{n}" if n else f"{version:9} {key:13} {ok}")


if __name__ == "__main__":
    main()
