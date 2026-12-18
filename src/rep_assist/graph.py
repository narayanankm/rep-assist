from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from rep_assist.nodes import (
    build_persona,
    doctor_reply,
    identify_doctor,
    judge_turn,
    prep_agent,
    rep_turn,
    route_after_prep,
    route_after_rep,
    score,
)
from rep_assist.state import RepAssistState
from rep_assist.tools import TOOLS

builder = StateGraph(RepAssistState)

builder.add_node("identify_doctor", identify_doctor)
builder.add_node("prep_agent", prep_agent)
builder.add_node("tools", ToolNode(TOOLS, messages_key="prep_messages"))
builder.add_node("build_persona", build_persona)
builder.add_node("rep_turn", rep_turn)
builder.add_node("judge_turn", judge_turn)
builder.add_node("doctor_reply", doctor_reply)
builder.add_node("score", score)

builder.add_edge(START, "identify_doctor")
builder.add_edge("identify_doctor", "prep_agent")
builder.add_conditional_edges("prep_agent", route_after_prep)
builder.add_edge("tools", "prep_agent")
builder.add_edge("build_persona", "rep_turn")
builder.add_conditional_edges("rep_turn", route_after_rep)
builder.add_edge("judge_turn", "doctor_reply")
builder.add_edge("doctor_reply", "rep_turn")
builder.add_edge("score", END)

graph = builder.compile(checkpointer=InMemorySaver())


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())