from agno.agent import Agent
from agno.db.sqlite import SqliteDb
from agno.models.openai import OpenAIChat
from agno.os import AgentOS
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.python import PythonTools

from dotenv import load_dotenv
load_dotenv()

# Setup SQLite database
db = SqliteDb(db_file="tmp/agentos.db")

# Create agents with different tools
web_agent = Agent(
    name="Web Research Agent",
    id="web_agent",
    model=OpenAIChat(id="gpt-4o-mini"),
    tools=[DuckDuckGoTools()],
    db=db,
    enable_user_memories=True,
    add_history_to_context=True,
    markdown=True,
)

python_agent = Agent(
    name="Python Code Agent", 
    id="python_agent",
    model=OpenAIChat(id="gpt-4o-mini"),
    tools=[PythonTools()],
    db=db,
    enable_user_memories=True,
    add_history_to_context=True,
    markdown=True,
)

# Create AgentOS
agent_os = AgentOS(
    name="MyAgentOS",
    description="AgentOS with SQLite and multiple tools",
    agents=[web_agent, python_agent],
)

app = agent_os.get_app()

if __name__ == "__main__":
    agent_os.serve(app="agentos:app", port=7777)