# rep-assist

Rep Assist is a LangGraph practice app for pharma sales reps. A rep types something like
*"I am going to visit Dr. Fischer. Help me prepare."* The app looks the doctor up, reads 12 months
of prescription data and the CRM visit notes, and writes a short briefing. Then it plays the doctor
in a role-play: the doctor's opinion of Pfizer comes from the prescription numbers, and their
attitude (rude, passive or enthusiastic) comes from the visit notes. Rapport goes up or down with
each line the rep says. When the rep types `exit` or `close`, a coach scores the rehearsal out of
100 and gives specific feedback.

All data is synthetic.

## How it works

```mermaid
flowchart TD
    START([START]) --> identify[identify_doctor]
    identify --> prep[prep_agent: LLM with tools]
    prep -->|tool call| tools[tools]
    tools --> prep
    prep -->|briefing written| persona[build_persona]
    persona --> rep[rep_turn: interrupt, wait for the rep]
    rep -->|exit or close| score[score]
    rep -->|anything else| judge[judge_turn: rapport changes]
    judge --> doctor[doctor_reply]
    doctor --> rep
    score --> END([END])
```

It uses LangGraph state, conditional edges, a tool loop, `interrupt()` with `Command(resume=...)`,
an in-memory checkpointer, structured output and a custom reducer. The prep agent can call three
tools: `lookup_prescriber_rx`, `get_crm_notes` and `get_state_benchmark`.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Python 3.14 (pinned in `.python-version`).

```powershell
uv sync
```

Create a `.env` file in the project root. It is ignored by git.

```
FIREWORKS_API_KEY=...
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=...
```

The LLM is Fireworks AI (`langchain-fireworks`, `MODEL = "auto"` in `src/rep_assist/settings.py`).
LangSmith is used for tracing, feedback and evaluations.

## Run

Start a rehearsal in the terminal:

```powershell
uv run python -m rep_assist.main
```

Other entry points:

| Command | What it does |
|---|---|
| `uv run python -m rep_assist.graph` | Prints the graph as a Mermaid diagram |
| `uv run python -m rep_assist.check_model` | Checks that the model handles tool calls and structured output |
| `uv run python -m rep_assist.evaluate` | Runs scripted good and bad reps against Dr. Fischer and compares scores |
| `uv run python -m rep_assist.evals` | Creates LangSmith datasets and runs evaluations |
| `uv run python -m rep_assist.datagen.generate_data` | Regenerates the synthetic CSVs in `data/` |

## Data

| File | Contents |
|---|---|
| `data/prescribers.csv` | Cardiologists: id, name, city, state |
| `data/rx_monthly.csv` | 12 months of prescription counts (TRx) per prescriber, Pfizer brand vs. competitor |
| `data/crm_visits.csv` | Rep visit notes: date, channel, product, length, notes, next step |
| `data/persona_answer_key.csv` | Expected loyalty and temperament per prescriber, used by the evaluations |

## Project layout

```
src/rep_assist/
  main.py          terminal rehearsal loop
  graph.py         graph wiring
  nodes.py         node functions and routers
  state.py         graph state
  tools.py         tools for the prep agent
  data_access.py   CSV loading and share calculations
  settings.py      model setup
  evaluate.py      scripted good/bad rep comparison
  evals.py         LangSmith datasets and evaluators
  datagen/         synthetic data generator
```
