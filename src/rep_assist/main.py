import uuid

from langchain_core.tracers.langchain import wait_for_all_tracers
from langgraph.types import Command
from langsmith import Client

from rep_assist.graph import graph

client = Client()


def ask_rep():
    while True:
        line = input("\nRep: ").strip()
        if line:
            return line


def main():
    thread_id = str(uuid.uuid4())
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": "rehearsal_turn",
        "tags": ["rep-assist", "terminal"],
    }
    print("Rep Assist. Example: I am going to visit Dr. Fischer. Help me prepare.")

    run_id = uuid.uuid4()
    result = graph.invoke({"request": ask_rep()}, {**config, "run_id": run_id})

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n{payload['speaker']}: {payload['text']}")

        rapport = graph.get_state(config).values.get("rapport")
        if rapport is not None:
            print(f"   [rapport {rapport}/10]")

        run_id = uuid.uuid4()
        result = graph.invoke(Command(resume=ask_rep()), {**config, "run_id": run_id})

    print("\n--- Rehearsal closed ---")
    print("\nTurn by turn:")
    for note in result["turn_notes"]:
        print(f"  {note}")
    print(f"\nSCORE {result['score']}/100")
    print(result["feedback"])

    client.create_feedback(
        run_id,
        key="rehearsal_score",
        score=result["score"] / 100,
        comment=result["prescriber_name"],
    )
    wait_for_all_tracers()
    print(f"\nThread ID for LangSmith: {thread_id}")


if __name__ == "__main__":
    main()