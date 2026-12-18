from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.types import interrupt
from pydantic import BaseModel, Field
from rep_assist.settings import llm_creative, llm_strict
from rep_assist.tools import TOOLS

from rep_assist.data_access import (
    classify_inclination,
    find_prescribers,
    get_prescriber,
    rx_for,
    share_trend,
    visits_for,
)

# ---------- identify_doctor ----------

def identify_doctor(state):
    text = state["request"]
    while True:
        matches = find_prescribers(text)
        if len(matches) == 1:
            break
        if not matches:
            question = "I could not find that doctor. Type the doctor's last name or ID (e.g. P0015):"
        else:
            options = ", ".join(f"{d['prescriber_id']} {d['name']} ({d['state']})" for d in matches)
            question = f"Several doctors match: {options}. Type the ID you mean:"
        text = interrupt({"speaker": "Coach", "text": question})

    doc = matches[0]
    return {"prescriber_id": doc["prescriber_id"], "prescriber_name": doc["name"]}

# ---------- prep_agent and its tool loop ----------

PREP_SYSTEM = """You are a sales coach preparing a Pfizer sales rep for a visit to a cardiologist.
First call the tools to get the doctor's prescription data, recent CRM notes and the state benchmark.
When you have the results, write a briefing of at most 150 words under these headings:
Snapshot, Prescribing trend, Past visits, Likely objections, Suggested opening.
Use only facts from the tool results. Do not invent numbers."""

prep_llm = llm_strict.bind_tools(TOOLS)


def prep_agent(state):
    new_messages = []
    if not state["prep_messages"]:
        doc = get_prescriber(state["prescriber_id"])
        new_messages.append(HumanMessage(
            f"Prepare me for a visit to {doc['name']} "
            f"(prescriber_id {doc['prescriber_id']}, {doc['specialty']}, "
            f"{doc['practice']}, state {doc['state']})."
        ))

    history = [SystemMessage(PREP_SYSTEM)] + state["prep_messages"] + new_messages
    response = prep_llm.invoke(history)

    update = {"prep_messages": new_messages + [response]}
    if not response.tool_calls:
        update["briefing"] = response.content
    return update


def route_after_prep(state) -> Literal["tools", "build_persona"]:
    last_message = state["prep_messages"][-1]
    if last_message.tool_calls:
        return "tools"
    return "build_persona"
# ---------- build_persona ----------

START_RAPPORT = {"rude": 2, "passive": 5, "enthusiastic": 8}

TEMPERAMENT_SYSTEM = """You read a pharma sales rep's CRM visit notes about one doctor.
Decide the doctor's usual temperament towards reps:
- rude: impatient, dismissive, cuts visits short, hostile to industry
- passive: polite but disengaged, few questions, no commitments
- enthusiastic: engaged, asks questions, welcomes follow-ups
Base it on behaviour described in the notes and on visit length."""


class TemperamentRead(BaseModel):
    temperament: Literal["rude", "passive", "enthusiastic"]
    evidence: str = Field(description="One sentence citing behaviour from the notes")


temperament_reader = llm_strict.with_structured_output(TemperamentRead)


def build_persona(state):
    pid = state["prescriber_id"]

    first, last = share_trend(rx_for(pid))
    inclination, trend = classify_inclination(first, last)

    notes = "\n".join(
        f"- {v['visit_date']} ({v['duration_min']} min): {v['notes']}" for v in visits_for(pid)
    )
    read = temperament_reader.invoke([SystemMessage(TEMPERAMENT_SYSTEM), HumanMessage(notes)])

    return {
        "inclination": inclination,
        "trend": trend,
        "temperament": read.temperament,
        "persona_evidence": read.evidence,
        "rapport": START_RAPPORT[read.temperament],
    }

# ---------- rep_turn (the human pause) ----------

EXIT_WORDS = {"exit", "close", "quit"}


def rep_turn(state):
    if state["messages"]:
        payload = {"speaker": state["prescriber_name"], "text": state["messages"][-1].content}
    else:
        payload = {
            "speaker": "Coach",
            "text": state["briefing"]
            + "\n\nRole-play starts now. You speak first. Type exit or close to finish.",
        }

    rep_line = interrupt(payload)

    if rep_line.strip().lower() in EXIT_WORDS:
        return {"ended": True}
    return {"messages": [HumanMessage(rep_line)]}


def route_after_rep(state) -> Literal["judge_turn", "score"]:
    if state.get("ended"):
        return "score"
    return "judge_turn"

# ---------- judge_turn ----------

def mood_from_rapport(rapport):
    if rapport <= 3:
        return "rude"
    if rapport <= 6:
        return "passive"
    return "enthusiastic"


def transcript(messages, doctor_name):
    lines = []
    for m in messages:
        speaker = "Rep" if isinstance(m, HumanMessage) else doctor_name
        lines.append(f"{speaker}: {m.content}")
    return "\n".join(lines)


JUDGE_SYSTEM = """You are a pharma sales coach watching a rep rehearse a visit with {name}.
The doctor is currently {mood} and leans towards {inclination} products.
Rate only the rep's LATEST line:
+1 = clear, respects the doctor's time, asks a good question, handles an objection, or uses data honestly and on-label
 0 = neutral or small talk
-1 = pushy, vague, ignores what the doctor said, rambles, or makes an unsupported or off-label claim
Write a one-sentence note explaining the rating."""


class TurnJudgement(BaseModel):
    delta: int = Field(ge=-1, le=1, description="-1, 0 or +1")
    note: str = Field(description="One sentence explaining the rating")


turn_judge = llm_strict.with_structured_output(TurnJudgement)


def judge_turn(state):
    name = state["prescriber_name"]
    system = JUDGE_SYSTEM.format(
        name=name,
        mood=mood_from_rapport(state["rapport"]),
        inclination=state["inclination"],
    )
    recent = transcript(state["messages"][-4:], name)
    judgement = turn_judge.invoke([SystemMessage(system), HumanMessage(recent)])

    rapport = max(0, min(10, state["rapport"] + judgement.delta))
    turn_number = len(state["turn_notes"]) + 1
    note = f"Turn {turn_number} ({judgement.delta:+d}, rapport {rapport}): {judgement.note}"
    return {"rapport": rapport, "turn_notes": [note]}

# ---------- doctor_reply ----------

INCLINATION_TEXT = {
    "Pfizer": "You prefer Pfizer's drugs (Eliquis, Vyndamax) and use them for most patients.",
    "Competitor": "You prefer the competitor drugs (Xarelto, Attruby) and see little reason to switch.",
    "Neutral": "You use Pfizer and competitor drugs about equally and decide patient by patient.",
}

TREND_TEXT = {
    "warming to Pfizer": "Lately you have been prescribing more Pfizer.",
    "drifting to competitor": "Lately you have been moving patients away from Pfizer.",
    "stable": "Your habits have not changed this year.",
}

MOOD_TEXT = {
    "rude": "Impatient and curt. You have very little time, you interrupt, and you distrust industry data.",
    "passive": "Polite but noncommittal. Short answers, few questions, and you avoid agreeing to anything specific.",
    "enthusiastic": "Engaged and friendly. You ask follow-up questions and are open to a next step.",
}

DOCTOR_SYSTEM = """You are {name}, a {specialty} doctor at {practice}. A Pfizer sales rep is visiting you.
Stay in character as the doctor. Never say you are an AI and never coach the rep.

Your view of the drugs: {inclination_text} {trend_text}
Your mood right now: {mood_text}

Rules:
- Reply in 1 to 3 short sentences, like a busy doctor talking.
- Raise realistic concerns such as dosing, bleeding risk, cost or prior authorization.
- Do not quote specific numbers or studies yourself.
- If the rep pushes too hard or makes a claim without evidence, push back."""


def doctor_reply(state):
    doc = get_prescriber(state["prescriber_id"])
    system = DOCTOR_SYSTEM.format(
        name=doc["name"],
        specialty=doc["specialty"],
        practice=doc["practice"],
        inclination_text=INCLINATION_TEXT[state["inclination"]],
        trend_text=TREND_TEXT[state["trend"]],
        mood_text=MOOD_TEXT[mood_from_rapport(state["rapport"])],
    )
    response = llm_creative.invoke([SystemMessage(system)] + state["messages"])
    return {"messages": [AIMessage(response.content)]}

# ---------- score ----------

SCORE_SYSTEM = """You are a pharma sales trainer grading a rep's rehearsal with {name}.
The doctor leans towards {inclination} products ({trend}).
The doctor started {start_mood} and ended {end_mood}: rapport {start}/10 at the start, {end}/10 at the end.

Grade the REP only, with this rubric:
- opening (0-15): states a clear purpose and respects the doctor's time
- discovery (0-20): asks open questions about patients and needs, and listens
- objection_handling (0-25): acknowledges each concern and answers it directly
- data_use (0-20): uses evidence accurately and on-label, with no exaggerated or unsupported claims
- close (0-20): asks for a specific next step

The coach's note for every turn is included. Be strict: an average rep scores about 60.
In went_well and to_improve, refer to what the rep actually said."""


class ScoreCard(BaseModel):
    opening: int = Field(ge=0, le=15)
    discovery: int = Field(ge=0, le=20)
    objection_handling: int = Field(ge=0, le=25)
    data_use: int = Field(ge=0, le=20)
    close: int = Field(ge=0, le=20)
    went_well: list[str] = Field(description="2 or 3 specific things the rep did well")
    to_improve: list[str] = Field(description="2 or 3 specific, actionable improvements")


grader = llm_strict.with_structured_output(ScoreCard)

def format_feedback(card, start, end):
    lines = [
        f"Opening              {card.opening:>2}/15",
        f"Discovery            {card.discovery:>2}/20",
        f"Objection handling   {card.objection_handling:>2}/25",
        f"Data use (on-label)  {card.data_use:>2}/20",
        f"Close                {card.close:>2}/20",
        f"Rapport              {start} -> {end} (out of 10)",
        "",
        "Went well:",
    ]
    lines += [f"  + {item}" for item in card.went_well]
    lines.append("To improve:")
    lines += [f"  - {item}" for item in card.to_improve]
    return "\n".join(lines)

def score(state):
    if not state["messages"]:
        return {"score": 0, "feedback": "No rehearsal took place: you closed before saying anything."}

    name = state["prescriber_name"]
    start = START_RAPPORT[state["temperament"]]
    end = state["rapport"]
    system = SCORE_SYSTEM.format(
        name=name,
        inclination=state["inclination"],
        trend=state["trend"],
        start_mood=mood_from_rapport(start),
        end_mood=mood_from_rapport(end),
        start=start,
        end=end,
    )
    material = (
        "TRANSCRIPT\n" + transcript(state["messages"], name)
        + "\n\nCOACH NOTES PER TURN\n" + "\n".join(state["turn_notes"])
    )
    card = ask_structured(grader, [SystemMessage(system), HumanMessage(material)])
    
    total = card.opening + card.discovery + card.objection_handling + card.data_use + card.close
    return {"score": total, "feedback": format_feedback(card, start, end)}

def ask_structured(reader, messages, tries=3):
    for _ in range(tries):
        result = reader.invoke(messages)
        if result is not None:
            return result
    raise RuntimeError(f"No structured answer after {tries} tries. Try a direct model ID in settings.py.")