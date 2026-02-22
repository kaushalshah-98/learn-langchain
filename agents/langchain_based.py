from langchain.agents import create_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool

# 1. Setup Model
llm = ChatOllama(model="llama3.1", temperature=0)

# 2. Define Tools
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

tools = [get_weather]

# 3. Create the Agent
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant. Use tools to answer. Speak naturally."
)

# 4. Run the Agent
def run_example():
    response = agent.invoke(
        {"messages": [("user", "What is the weather in Gujarat?")]}
    )
    
    # Print only the last message (the final answer)
    print(response["messages"][-1].content)

if __name__ == "__main__":
    run_example()