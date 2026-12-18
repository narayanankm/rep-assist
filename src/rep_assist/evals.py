from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import Client
from pydantic import BaseModel, Field

from rep_assist.data_access import read_csv
from rep_assist.evals import BAD_REP, GOOD_REP, run_script
from rep_assist.nodes import build_persona
from rep_assist.settings import llm_strict

client = Client()

PERSONA_DATASET = "rep-assist-persona"
REHEARSAL_DATASET = "rep-assist-rehearsals"

# ---------- 1. Datasets ----------

PERSONA_DOCTORS = [
    "P0002", "P0003", "P0005", "P0008", "P0011", "P0014",
    "P0015", "P0018", "P0021", "P0027", "P0033", "P0036",
]


def create_persona_dataset():
    if client.has_dataset(dataset_name=PERSONA_DATASET):
        print(f"{PERSONA_DATASET} already exists, skipping")
        return

    answer_key = {r["prescriber_id"]: r for r in read_csv("persona_answer_key.csv")}
    dataset = client.create_dataset(
        PERSONA_DATASET, description="Doctors with the hidden loyalty and temperament from the generator"
    )
    examples = []
    for pid in PERSONA_DOCTORS:
        truth = answer_key[pid]
        examples.append({
            "inputs": {"prescriber_id": pid},
            "outputs": {"loyalty": truth["loyalty"], "temperament": truth["temperament"]},
        })
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created {PERSONA_DATASET} with {len(examples)} examples")

AVERAGE_REP = [
    "Hi Dr. Fischer, I wanted to talk about Eliquis today.",
    "It is a good option for a lot of your AFib patients.",
    "On bleeding, I think it compares fine, but I can check.",
    "Thanks for your time, I will stop by again sometime.",
]


def create_rehearsal_dataset():
    if client.has_dataset(dataset_name=REHEARSAL_DATASET):
        print(f"{REHEARSAL_DATASET} already exists, skipping")
        return

    dataset = client.create_dataset(
        REHEARSAL_DATASET, description="Scripted reps with a known expected score range"
    )
    examples = [
        {
            "inputs": {"label": "good", "rep_lines": GOOD_REP},
            "outputs": {"min_score": 60, "max_score": 100, "rapport": "up"},
        },
        {
            "inputs": {"label": "average", "rep_lines": AVERAGE_REP},
            "outputs": {"min_score": 30, "max_score": 70, "rapport": "any"},
        },
        {
            "inputs": {"label": "bad", "rep_lines": BAD_REP},
            "outputs": {"min_score": 0, "max_score": 35, "rapport": "down"},
        },
    ]
    client.create_examples(dataset_id=dataset.id, examples=examples)
    print(f"Created {REHEARSAL_DATASET} with {len(examples)} examples")

# ---------- 2. Persona experiment ----------

EXPECTED_TREND = {
    "pfizer_loyal": "stable",
    "competitor_loyal": "stable",
    "split": "stable",
    "switching_to_pfizer": "warming to Pfizer",
    "switching_to_competitor": "drifting to competitor",
}


def persona_target(inputs):
    persona = build_persona({"prescriber_id": inputs["prescriber_id"]})
    return {
        "inclination": persona["inclination"],
        "trend": persona["trend"],
        "temperament": persona["temperament"],
        "evidence": persona["persona_evidence"],
    }


def trend_correct(outputs, reference_outputs):
    return outputs["trend"] == EXPECTED_TREND[reference_outputs["loyalty"]]


def temperament_correct(outputs, reference_outputs):
    return outputs["temperament"] == reference_outputs["temperament"]

# ---------- 3. Rehearsal experiment ----------

def rehearsal_target(inputs):
    result, rapport_path = run_script(inputs["rep_lines"])
    return {
        "score": result["score"],
        "feedback": result["feedback"],
        "rapport_path": rapport_path,
    }


def score_in_range(outputs, reference_outputs):
    return reference_outputs["min_score"] <= outputs["score"] <= reference_outputs["max_score"]


def rapport_direction(outputs, reference_outputs):
    start, end = outputs["rapport_path"][0], outputs["rapport_path"][-1]
    expected = reference_outputs["rapport"]
    if expected == "up":
        return end > start
    if expected == "down":
        return end < start
    return True

class FeedbackGrade(BaseModel):
    specific: bool = Field(description="True if the feedback refers to things the rep actually said")
    reason: str = Field(description="One sentence")


feedback_judge = llm_strict.with_structured_output(FeedbackGrade)

FEEDBACK_JUDGE_SYSTEM = """You check a sales coach's feedback to a rep.
Feedback is specific if it quotes or clearly paraphrases the rep's own lines.
Generic advice such as "build more rapport" is not specific."""


def feedback_is_specific(inputs, outputs):
    material = (
        "REP LINES\n" + "\n".join(inputs["rep_lines"])
        + "\n\nCOACH FEEDBACK\n" + outputs["feedback"]
    )
    grade = feedback_judge.invoke([SystemMessage(FEEDBACK_JUDGE_SYSTEM), HumanMessage(material)])
    if grade is None:
        return {"key": "feedback_is_specific", "score": None, "comment": "Judge returned nothing"}
    return {"key": "feedback_is_specific", "score": grade.specific, "comment": grade.reason}

def good_beats_bad(inputs, outputs):
    scores = {}
    for example_inputs, example_outputs in zip(inputs, outputs):
        scores.setdefault(example_inputs["label"], []).append(example_outputs["score"])
    good = sum(scores["good"]) / len(scores["good"])
    bad = sum(scores["bad"]) / len(scores["bad"])
    return {"key": "good_minus_bad", "score": good - bad}

# ---------- 4. Run ----------

def main():
    create_persona_dataset()
    create_rehearsal_dataset()

    client.evaluate(
        persona_target,
        data=PERSONA_DATASET,
        evaluators=[trend_correct, temperament_correct],
        experiment_prefix="persona",
        max_concurrency=4,
    )

    client.evaluate(
        rehearsal_target,
        data=REHEARSAL_DATASET,
        evaluators=[score_in_range, rapport_direction, feedback_is_specific],
        summary_evaluators=[good_beats_bad],
        experiment_prefix="rehearsal",
        num_repetitions=2,
        max_concurrency=2,
    )

    print("Done. Open LangSmith > Datasets & Experiments to see the results.")


if __name__ == "__main__":
    main()