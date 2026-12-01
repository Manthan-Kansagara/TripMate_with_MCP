import os
import certifi
from dotenv import load_dotenv

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

from typing import TypedDict, Annotated
import operator
import uuid
import asyncio
import psycopg
from psycopg.rows import dict_row

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.messages import (
    AnyMessage,
    HumanMessage,
    AIMessage,
    SystemMessage,
)
from langchain_groq import ChatGroq

# from tools.tavily_tool import tavily_search
# from tools.flight_tool import search_flights
from mcp_client import (
    tavily_mcp_search,
    aviation_mcp_call,
    extract_destination,
    forecast_mcp_search,
    weather_mcp_search,
)


def get_database_url():
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise ValueError(
            "DATABASE_URL is missing. Please add your Render PostgreSQL External Database URL to .env"
        )

    if "sslmode=" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url = f"{database_url}{separator}sslmode=require"

    return database_url


GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Please add it to your .env file.")


# =========================
# LLM
# =========================

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    api_key=GROQ_API_KEY,
    max_tokens=4096
)


# =========================
# State
# =========================


class TravelState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]
    user_query: str
    flight_results: str
    hotel_results: str
    itinerary: str
    llm_calls: int
    weather_results: str


# =========================
# Flight Agent
# =========================

# def flight_agent(state: TravelState):
#     query = state["user_query"]
#     flight_data = search_flights(query)

#     return {
#         "flight_results": flight_data,
#         "messages": [
#             AIMessage(content="Flight results fetched.")
#         ],
#         "llm_calls": state.get("llm_calls", 0) + 1
#     }



def _compact_data(data, max_chars=1200):
    """Convert tool results into compact text and cap their size before LLM prompts."""
    import json

    if isinstance(data, str):
        text = data
    elif isinstance(data, (dict, list, tuple)):
        text = json.dumps(data, ensure_ascii=False, default=str)
    else:
        # MCP tools may return content blocks (e.g. [{type: 'text', text: ...}]).
        content = getattr(data, "content", None)
        if content is not None:
            chunks = []
            for item in content:
                item_text = getattr(item, "text", None)
                if item_text:
                    chunks.append(item_text)
                elif isinstance(item, dict) and item.get("text"):
                    chunks.append(item["text"])
            text = "\n".join(chunks) if chunks else str(data)
        else:
            text = str(data)

    return text[:max_chars]


# Flight Agent

def flight_agent(state: TravelState):
    print("\n[Flight Agent] Starting airport lookup")
    query = state["user_query"]

    try:
        destination = extract_destination(query)
        print(f"[Flight Agent] Destination extracted: {destination}")

        # Remote Aviationstack MCP tools use 'airports' (not list_airports).
        airports = asyncio.run(
            aviation_mcp_call(
                "airports",
                {"search": destination, "limit": 3}
            )
        )

        airport_summary = _compact_data(airports, max_chars=1200)
        print(f"[Flight Agent] Airport results (compact): {airport_summary[:400]}")

        flight_data = (
            f"Destination: {destination}\n"
            "Airport search results (limited to 3):\n"
            f"{airport_summary}\n"
            "This is airport reference information only. It does not confirm live flights, "
            "flight schedules, availability, or ticket prices."
        )

    except Exception as e:
        print(f"[Flight Agent] Aviation data unavailable: {e}")
        flight_data = (
            "Airport lookup was unavailable. Do not assume live flights, schedules, "
            "or ticket prices are verified.\n"
            f"Details: {str(e)[:300]}"
        )

    return {
        "flight_results": flight_data,
        "messages": [AIMessage(content="Airport reference data retrieved.")],
        # Destination extraction uses one LLM call in mcp_client.
        "llm_calls": state.get("llm_calls", 0) + 1
    }


# =========================
# Hotel Agent
# =========================


def hotel_agent(state: TravelState):
    query = f"Best hotels for {state['user_query']}"
    # hotel_results = tavily_search(query)
    hotel_results = asyncio.run(tavily_mcp_search(query))
    hotel_results = _compact_data(hotel_results, max_chars=2500)
    print(f"[Hotel Agent] Search results trimmed to {len(hotel_results)} characters")

    return {
        "hotel_results": hotel_results,
        "messages": [AIMessage(content="Hotel information fetched.")],
        "llm_calls": state.get("llm_calls", 0),
    }


# =========================
# Weather Agent
# =========================


def weather_agent(state: TravelState):

    city = extract_destination(state["user_query"])

    weather_data = asyncio.run(weather_mcp_search(city))
    forecast_data = asyncio.run(forecast_mcp_search(city))

    weather_data = _compact_data(weather_data, max_chars=700)
    forecast_data = _compact_data(forecast_data, max_chars=900)
    print(f"[Weather Agent] Weather/forecast data compacted for {city}")

    return {
        "weather_results": f"Current Weather:\n{weather_data}\n\nForecast:\n{forecast_data}",
        "messages": [AIMessage(content="Weather information fetched")],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Itinerary Agent
# =========================


def itinerary_agent(state: TravelState):
    prompt = f"""
Create a practical, concise travel itinerary using the available information.

User request:
{state['user_query'][:700]}

Flight/airport guidance:
{state['flight_results'][:1200]}

Hotel options:
{state['hotel_results'][:2500]}

Weather:
{state['weather_results'][:1600]}

Return a useful itinerary with day-by-day activities, approximate timing, practical
transport advice, and budget considerations only when supported by the information.
Do not invent live flight schedules, ticket prices, hotel prices, or exact weather.
Keep the response under 700 words.
"""

    response = llm.invoke(
        [
            SystemMessage(content="You are a practical travel planner. Be concise and avoid unsupported claims."),
            HumanMessage(content=prompt),
        ]
    )

    return {
        "itinerary": response.content,
        "messages": [response],
        "llm_calls": state.get("llm_calls", 0) + 1,
    }


# =========================
# Final Response Agent
# =========================


def final_agent(state: TravelState):
    """Return the itinerary directly; avoid sending all gathered data through a second LLM call."""
    final_text = state.get("itinerary", "")
    if not final_text:
        final_text = "I could not generate an itinerary from the available information."

    return {
        "messages": [AIMessage(content=final_text)],
        "llm_calls": state.get("llm_calls", 0),
    }


# =========================
# Build Graph
# =========================

graph = StateGraph(TravelState)

graph.add_node("flight_agent", flight_agent)
graph.add_node("hotel_agent", hotel_agent)
graph.add_node("weather_agent", weather_agent)
graph.add_node("itinerary_agent", itinerary_agent)
graph.add_node("final_agent", final_agent)

graph.add_edge(START, "flight_agent")
graph.add_edge("flight_agent", "hotel_agent")
graph.add_edge("hotel_agent", "weather_agent")
graph.add_edge("weather_agent", "itinerary_agent")
graph.add_edge("itinerary_agent", "final_agent")
graph.add_edge("final_agent", END)


# =========================
# PostgreSQL Checkpointer
# =========================
DATABASE_URL = get_database_url()

_conn = psycopg.connect(DATABASE_URL, autocommit=True, row_factory=dict_row)

checkpointer = PostgresSaver(_conn)
checkpointer.setup()

travel_graph = graph.compile(checkpointer=checkpointer)


# =========================
# Function for FastAPI
# =========================


def run_travel_agent(user_input: str, thread_id: str | None = None):
    if not thread_id:
        thread_id = f"user_{uuid.uuid4().hex}"

    config = {"configurable": {"thread_id": thread_id}}

    result = travel_graph.invoke(
        {
            "messages": [HumanMessage(content=user_input)],
            "user_query": user_input,
            "flight_results": "",
            "hotel_results": "",
            "weather_results": "",
            "itinerary": "",
            "llm_calls": 0,
        },
        config=config,
    )

    final_answer = result["messages"][-1].content

    return {
        "thread_id": thread_id,
        "answer": final_answer,
        "flight_results": result.get("flight_results", ""),
        "hotel_results": result.get("hotel_results", ""),
        "weather_results": result.get("weather_results", ""),
        "itinerary": result.get("itinerary", ""),
        "llm_calls": result.get("llm_calls", 0),
    }
