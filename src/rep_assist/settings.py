from pathlib import Path

from dotenv import load_dotenv
from langchain_fireworks import ChatFireworks

load_dotenv()

DATA_DIR = Path("data")
MODEL = "auto"

llm_creative = ChatFireworks(model=MODEL, temperature=0.8, max_tokens=300)
llm_strict = ChatFireworks(model=MODEL, temperature=0, max_tokens=2000)