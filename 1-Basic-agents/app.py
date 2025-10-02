from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools
from dotenv import load_dotenv

load_dotenv()

agent = Agent(
    model=OpenAIChat(id="gpt-4o"),
    description="An assistant that answers questions.",
    tools=[DuckDuckGoTools()],
    markdown=True,
)

agent.print_response("Tell me recent AI related news", stream=True)