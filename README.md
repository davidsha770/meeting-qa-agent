# meeting-qa-agent

A small LangGraph project, built step by step as a way to learn LangGraph coming from agents written
without a framework (raw OpenAI tool calling). The agent answers questions about a local text file of
fictional meetings, and the last step measures whether a deterministic verification node actually helps.

Learning notes (in Hebrew): [NOTES.md](NOTES.md).

## Setup

```bash
uv sync
cp .env.example .env      # then put your OPENAI_API_KEY in .env
```

The model is `gpt-4o-mini` (via `langchain-openai`).

## The steps

| File | What it adds |
|---|---|
| `step1.py` | Minimal graph: one node that calls the LLM. State, node, edge, `compile`, `invoke`, and a reducer on `messages`. |
| `reducer_demo.py` | No LLM. Shows what a reducer does and that `invoke` keeps no memory between calls. |
| `step2.py` | Two tools (keyword search over `meetings.txt`, a safe arithmetic calculator) with `ToolNode` and a conditional edge that loops between the model and the tools. |
| `step3.py` | A `verify` node, plain code and no LLM: every number and name in the answer must appear in the file, the tool results or the question. If not, the agent is sent back with a note, up to a retry limit. |
| `questions.py`, `experiment.py` | 10 questions (6 answerable, 4 not in the file), run 5 times each across 4 variants: with and without `verify`, and with a full or weak system prompt. Raw results go to `results.jsonl`. |

Run a step with `uv run step1.py` (and likewise for the other steps). The experiment makes about 200 runs
of the agent and is started with `uv run experiment.py`.

```
START -> agent <-> tools
          |
          v
        verify --(failed, retries left)--> agent
          |
          v
         END
```

## What the experiment showed

On these 10 questions the agent was already right 94-100% of the time in every variant, and it never made up
a fact, so the verifier had almost nothing to fix. It sent the agent back in 1 of 50 runs on the full prompt and
0 of 50 on the weak one. The small differences between variants are noise, not an effect of verification.

Two things that did matter along the way:

- **A crude verifier hurts.** The first version flagged capitalized words at the start of sentences as "unknown
  names", rejected correct answers, and the agent gave in and replied that the information was missing.
- **The checker needs checking too.** A refusal regex that was too narrow produced fake failures and a fake improvement.

A deterministic check only tests that what was said is in the file. It cannot catch a wrong "there is no information"
answer. Testing that would need harder questions (false premises, a weaker model) and probably an LLM judge.
These were not run.

`results_v1.jsonl` holds the first run, made before those two fixes. `results.jsonl` holds the final one.

## Limitations

- 10 questions and 5 runs each is a small sample.
- `verify` skips the first word of each sentence, so a name at the start of a sentence is not checked.
- Correctness grading is keyword based, in `experiment.py`.
