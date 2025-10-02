from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools
from agno.tools.reasoning import ReasoningTools
from agno.team import Team

from dotenv import load_dotenv
load_dotenv()

# Create agents
web_agent = Agent(
    name="WebAgent",
    model=OpenAIChat(id="gpt-4o"),
    description="You are a helpful assistant that can answer questions using web search.",
    instructions=[
        "Use web search to find the most accurate and up-to-date information.",
        "Cite your sources when providing information.",
    ],
    tools=[DuckDuckGoTools()],
    read_tool_call_history=True,
    markdown=True,
)

finance_agent = Agent(
    name="FinanceAgent",
    model=OpenAIChat(id="gpt-4o"),
    description="You are a helpful assistant that can answer questions about finance and stock market.",
    instructions=[
        "Use financial data sources to provide accurate information.",
        "Cite your sources when providing information.",
    ],
    tools=[
        YFinanceTools()
    ],
    read_tool_call_history=True,
    markdown=True,
)

reasoning_finance_team = Team(
    name="AgentTeam",
    members=[web_agent, finance_agent],
    tools=[ReasoningTools(add_instructions=True)],
    model=OpenAIChat(id="gpt-4o"),
    description="You are a team of expert agents that can collaborate to answer questions.",
    instructions=[
        "Determine which agent is best suited to answer the question.",
        "If the question is about finance or stock market, use the FinanceAgent.",
        "If the question is about general knowledge or current events, use the WebAgent.",
        "If the question is ambiguous, ask clarifying questions to determine which agent to use.",
        "You can also use both agents if the question requires information from both domains.",
    ],
    show_members_responses=True,
    markdown=True,
)

# Example queries

reasoning_finance_team.print_response(
    """Compare the tech sector giants (AAPL, GOOGL, MSFT) performance:\n
    1. Get financial data for all three companies\n
    2. Analyze recent news affecting the tech sector\n
    3. Calculate comparative metrics and correlations\n
    4. Recommend portfolio allocation weights"""
)