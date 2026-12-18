from pydantic import BaseModel

from rep_assist.settings import llm_strict
from rep_assist.tools import get_state_benchmark

with_tools = llm_strict.bind_tools([get_state_benchmark])
reply = with_tools.invoke("What is the average Pfizer share in NC? Use the tool.")
print("Tool calls:", reply.tool_calls)


class YesNo(BaseModel):
    answer: bool
    reason: str


reader = llm_strict.with_structured_output(YesNo)
print("Structured:", reader.invoke("Is a cardiologist a heart doctor?"))