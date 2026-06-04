from dotenv import load_dotenv
import os
import requests
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

# tavily_api_key = os.environ.get("TAVILY_API_KEY")
# tavily_client = TavilyClient(api_key=tavily_api_key)


# @tool
# def search(query: str) -> str:
#     """Search the internet for general topics, news, or facts."""
#     print(f"Searching: {query}")
#     return tavily_client.search(query)

# @tool
# def search_weather(query: str) -> str:
#     """Search the internet for updated weather data."""
#     print(f"Searching: {query}")
#     return tavily_client.search(f"Weather data{query}")

# @tool
# def search_people(query: str) -> str:
#     """Search for information specifically about a person — biography, career, achievements."""
#     print(f"Searching person: {query}")
#     return tavily_client.search(f"person biography {query}")


# @tool
# def search_games(query: str) -> str:
#     """Search for information specifically about games — wikis, facts, tips."""
#     print(f"Searching person: {query}")
#     return tavily_client.search(f"game wiki facts {query}")


llm = ChatGoogleGenerativeAI(temperature=0, model="gemini-3.5-flash")

tools = [TavilySearch(), 
    # search, 
    # search_people, 
    # search_games, 
    # search_weather
]

llm_with_tools = llm.bind_tools(tools)
agent = create_agent(
    llm, 
    tools=tools,
    system_prompt="You are a helpful assistant. Always use the available tools to answer questions. Never generate function calls manually."

)

def main():
    result = agent.invoke({"messages": [HumanMessage(content="What is the current temperature in Fortaleza, Ceará?") ] })
    print(result)


if __name__ == "__main__":
    main()
