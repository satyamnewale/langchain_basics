from dataclasses import dataclass

from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain.tools import tool, ToolRuntime
from langchain_community.utilities import SQLDatabase

load_dotenv()

# ----------------------------
# Database
# ----------------------------

db = SQLDatabase.from_uri("sqlite:///Chinook.db")

# ----------------------------
# Runtime Context
# ----------------------------

@dataclass
class RuntimeContext:
    db: SQLDatabase


# ----------------------------
# Tool
# ----------------------------

@tool
def execute_sql(
    query: str,
    runtime: ToolRuntime[RuntimeContext],
) -> str:
    """
    Execute a SQLite SELECT query and return the results.
    """

    try:
        return runtime.context.db.run(query)
    except Exception as e:
        return f"Error: {e}"


# ----------------------------
# System Prompt
# ----------------------------

SYSTEM = """
You are a careful SQLite analyst.

Rules:
- Think step by step.
- Use the execute_sql tool whenever database information is needed.
- Only execute SELECT queries.
- Never use INSERT, UPDATE, DELETE, DROP, ALTER, CREATE, REPLACE or TRUNCATE.
- If the tool returns an error, fix the SQL and try again.
- If possible perform task in single query.
- Return a concise answer.
"""


# ----------------------------
# Agent
# ----------------------------

agent = create_agent(
    model="openai:gpt-4o-mini",
    tools=[execute_sql],
    system_prompt=SYSTEM,
    context_schema=RuntimeContext,
)


# ----------------------------
# Ask Question
# ----------------------------

question = "Which table has the largest number of rows?"

for step in agent.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ]
    },
    context=RuntimeContext(db=db),
    stream_mode="values",
):
    step["messages"][-1].pretty_print()