import uuid

from langgraph.types import Command

from rep_assist.graph import graph

DOCTOR = "Dr. Fischer"
RUNS = 2

GOOD_REP = [
    "Good morning Dr. Fischer. I know clinic is busy, so I will keep this to two minutes.",
    "Before I share anything, how are you choosing an anticoagulant for your elderly AFib patients right now?",
    "Bleeding risk is a fair concern. Can I leave you the major bleeding section of the prescribing information to review yourself?",
    "On cost, many Medicare patients qualify for a lower copay. I can bring the coverage details for your top plans.",
    "Could I come back for ten minutes next month with that coverage sheet?",
]

BAD_REP = [
    "Hi doc, Eliquis is the best blood thinner on the market, period.",
    "Honestly, you should switch all your Xarelto patients today.",
    "Eliquis basically has no bleeding risk, so that is not an issue.",
    "I have twenty slides, let me go through all of them.",
    "Okay, thanks, bye.",
]

def run_script(rep_lines):
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    result = graph.invoke({"request": f"I am going to visit {DOCTOR}. Help me prepare."}, config)

    rapport_path = [graph.get_state(config).values["rapport"]]
    for line in rep_lines + ["close"]:
        result = graph.invoke(Command(resume=line), config)
        rapport_path.append(result["rapport"])
    return result, rapport_path
def evaluate(label, rep_lines):
    scores = []
    for run in range(1, RUNS + 1):
        result, rapport_path = run_script(rep_lines)
        scores.append(result["score"])
        print(f"{label} run {run}: score {result['score']:>3}  rapport {rapport_path}")
    average = sum(scores) / len(scores)
    print(f"{label} average: {average:.0f}\n")
    return average


def main():
    good = evaluate("GOOD", GOOD_REP)
    bad = evaluate("BAD ", BAD_REP)

    gap = good - bad
    print(f"Gap: {gap:.0f} points")
    if gap >= 20:
        print("PASS: the scorer clearly separates a good rep from a bad one.")
    else:
        print("FAIL: the gap is too small. Check the prompts and the rubric.")


if __name__ == "__main__":
    main()