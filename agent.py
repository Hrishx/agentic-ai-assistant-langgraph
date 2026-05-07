from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama
import requests
from key import WEATHER_API_KEY, NEWS_API_KEY


llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0.7
)



WEATHER_API_KEY = WEATHER_API_KEY
NEWS_API_KEY = NEWS_API_KEY


# ---------------- STATE ---------------- #

class AgentState(TypedDict):
    user_input: str
    decision: str
    result: str



def get_weather(city):
    url = f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid={WEATHER_API_KEY}&units=metric"

    res = requests.get(url)

    if res.status_code != 200:
        return "Weather API Error"

    data = res.json()

    temp = data["main"]["temp"]
    desc = data["weather"][0]["description"]

    return f"Weather in {city}: {temp}°C with {desc}"


def get_news():

    url = f"https://newsapi.org/v2/top-headlines?country=us&category=technology&apiKey={NEWS_API_KEY}"

    res = requests.get(url)

    if res.status_code != 200:
        return "News API Error"

    data = res.json()

    articles = data["articles"][:5]

    headlines = [article["title"] for article in articles]

    return "\n".join(headlines)



def router_node(state: AgentState):

    user_input = state["user_input"]

    prompt = f"""
You are an intelligent routing agent.

Decide which tool should handle the user query.

Available tools:
- weather
- news
- general

Rules:
- If user asks weather -> return weather
- If user asks latest updates/news -> return news
- Otherwise -> return general

ONLY RETURN ONE WORD.
"""

    response = llm.invoke(prompt + "\nUser Query: " + user_input)

    decision = response.content.strip().lower()

    print("\nROUTER DECISION:", decision)

    return {"decision": decision}



def weather_node(state: AgentState):

    user_input = state["user_input"]

    words = user_input.split()

    if "in" in words:
        city = " ".join(words[words.index("in") + 1:])
    else:
        city = words[-1]

    result = get_weather(city)

    return {"result": result}



def news_node(state: AgentState):

    result = get_news()

    return {"result": result}



def general_node(state: AgentState):

    response = llm.invoke(state["user_input"])

    return {"result": response.content}



def route_decision(state: AgentState):

    decision = state["decision"]

    if decision == "weather":
        return "weather"

    elif decision == "news":
        return "news"

    else:
        return "general"



builder = StateGraph(AgentState)

builder.add_node("router", router_node)
builder.add_node("weather", weather_node)
builder.add_node("news", news_node)
builder.add_node("general", general_node)


builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    route_decision,
    {
        "weather": "weather",
        "news": "news",
        "general": "general"
    }
)

builder.add_edge("weather", END)
builder.add_edge("news", END)
builder.add_edge("general", END)

graph = builder.compile()



while True:

    user = input("\nAsk Something: ")

    if user.lower() == "exit":
        break

    initial_state = {
        "user_input": user,
        "decision": "",
        "result": ""
    }

    final_state = graph.invoke(initial_state)

    print("\nFINAL RESPONSE:\n")
    print(final_state["result"])