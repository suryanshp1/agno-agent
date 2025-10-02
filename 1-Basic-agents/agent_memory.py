from agno.agent import Agent
from agno.models.openai import OpenAIChat
from agno.knowledge.embedder.openai import OpenAIEmbedder
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.knowledge.knowledge import Knowledge
from agno.vectordb.lancedb import LanceDb, SearchType
from dotenv import load_dotenv

load_dotenv()

# Database connection
db_url = "postgresql+psycopg://ai:ai@localhost:5532/ai"

# Create knowledge base
knowledge = Knowledge(
    vector_db=LanceDb(
        uri="tmp/lancedb",
        table_name="recipes",
        search_type=SearchType.hybrid,
        embedder=OpenAIEmbedder(id="text-embedding-3-small"),
    ),
)

# Add PDF from URL
knowledge.add_content(
    url="https://agno-public.s3.amazonaws.com/recipes/ThaiRecipes.pdf"
)

# Create agent with knowledge
agent = Agent(
    model=OpenAIChat(id="gpt-4o"),
    description="You are a thai cuisine expert.",
    instructions=[
        "Use the provided knowledge to answer questions about Thai cuisine.",
        "If the answer is not in the knowledge, search on web for more information but prefer the knowledge.",
    ],
    knowledge=knowledge,
    search_knowledge=True,
    tools=[DuckDuckGoTools()],
)

# Query the knowledge base
agent.print_response("How to make Thai curry?", markdown=True)