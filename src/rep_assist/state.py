import operator
from typing import Annotated

from langchain_core.messages import AnyMessage
from langgraph.graph import MessagesState
from langgraph.graph.message import add_messages


class RepAssistState(MessagesState):
    request: str
    prescriber_id: str
    prescriber_name: str
    prep_messages: Annotated[list[AnyMessage], add_messages]
    briefing: str
    inclination: str
    trend: str
    temperament: str
    persona_evidence: str
    rapport: int
    turn_notes: Annotated[list[str], operator.add]
    ended: bool
    score: int
    feedback: str