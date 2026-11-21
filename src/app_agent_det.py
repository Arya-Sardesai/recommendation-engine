"""
Deterministic book agent -- local chat app (Part 2).

Run from the repo root:
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python -m streamlit run src/app_agent_det.py

Same page as app_agent.py (agent_ui.py), but the agent behind it is
agent_det.run_agent: code routes the request and picks the books, the model
only writes the reply (at most 2 calls). The terminal shows the route, the
details read from the request and the number of model calls for each turn.
Set $env:REC_AGENT_NO_LLM = "1" to reply from templates (no API calls).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import agent_ui  # noqa: E402
from agent_det import run_agent  # noqa: E402

agent_ui.run("book", run_agent)
