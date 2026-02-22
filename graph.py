from typing import TypedDict
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph
from llms import llm

prompt1 = ChatPromptTemplate.from_template(
    "What is the capital of {country}?"
)
prompt2 = ChatPromptTemplate.from_template(
    "What is the best single food to eat in {capital}?"
)
prompt3 = ChatPromptTemplate.from_template(
    "What is the best single place to visit in {capital}?"
)

## Step 1: Define State
class TravelState(TypedDict):
    country: str
    capital: str
    food: str
    places: str

## Step 2: Convert Each Step Into Nodes
def get_capital(state: TravelState) -> TravelState:
    response = (prompt1 | llm).invoke({"country": state["country"]})
    return {"capital": response.content}

def get_food(state: TravelState) -> TravelState:
    response = (prompt2 | llm).invoke({"capital": state["capital"]})
    return {"food": response.content}

def get_places(state: TravelState) -> TravelState:
    response = (prompt3 | llm).invoke({"capital": state["capital"]})
    return {"places": response.content}


## Step 3: Build the Graph
builder = StateGraph(TravelState)

builder.add_node("capital_node", get_capital)
builder.add_node("food_node", get_food)
builder.add_node("places_node", get_places)

builder.set_entry_point("capital_node")

builder.add_edge("capital_node", "food_node")
builder.add_edge("capital_node", "places_node")

builder.set_finish_point("places_node")

graph = builder.compile()


def main(): 
    result = graph.invoke({"country": "France"})
    print("## Country\n" + result["country"] + "\n")
    print("## Capital\n" + result["capital"] + "\n")
    print("## Food\n" + result["food"] + "\n")
    print("## Places\n" + result["places"])

def streaming_state():
    for chunk in graph.stream({"country": "France"}, stream_mode="updates"):
        for node_name, state_update in chunk.items():
            print(f"--- Finished Node: {node_name} ---")
            print(f"Update: {state_update}\n")

async def async_streaming_token():
    async for msg, metadata in graph.astream({"country": "France"}, stream_mode="messages"):
        if msg.content:
            print(msg.content, end="|", flush=True)

def streaming_token():
    for msg, metadata in graph.stream({"country": "France"}, stream_mode="messages"):
        if msg.content:
            print(msg.content, end="|", flush=True)


if __name__ == "__main__":
    streaming_token()
