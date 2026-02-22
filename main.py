from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel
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

chain = (
    # Step 1: get capital
    prompt1
    | llm
    | RunnableLambda(lambda m: {"capital": m.content})

    # Step 2: run food + places in parallel
    | RunnableParallel({
        "capital": lambda x: x["capital"],  # preserve capital
        "food": prompt2 | llm,
        "places": prompt3 | llm
    })

    # Step 3: flatten AIMessage objects
    | RunnableLambda(lambda x: {
        "capital": x["capital"],
        "food": x["food"].content,
        "places": x["places"].content
    })
)

def main():
    print("Hello! I am a chatbot that can answer questions about the capital of France.")
    response = chain.invoke({"country": "France"})
    print("## Capital\n" + response["capital"] + "\n")
    print("## Food\n" + response["food"] + "\n")
    print("## Places\n" + response["places"])

def batch():
    countries = ["France", "Germany", "Italy", "Spain", "Portugal"]
    results = chain.batch(inputs=[{"country": country} for country in countries])
    for result in results:
        print("## Capital\n" + result["capital"] + "\n")
        print("## Food\n" + result["food"] + "\n")
        print("## Places\n" + result["places"])

def streaming():
    for chunk in (prompt2 | llm).stream({"capital": "Paris"}):
        print(chunk.content, end="|", flush=True)

async def async_streaming():
    response = chain.astream({"country": "France"})
    async for chunk in response:
        print(chunk.content, end="", flush=True)

async def async_way():
    response = await chain.ainvoke({"country": "France"})
    print("## Capital\n" + response["capital"] + "\n")
    print("## Food\n" + response["food"] + "\n")
    print("## Places\n" + response["places"])

if __name__ == "__main__":
    streaming()

# from types import SimpleNamespace
# result = SimpleNamespace(**chain.invoke({"x": "LangChain"}))

# print(result.first)
# print(result.second)
