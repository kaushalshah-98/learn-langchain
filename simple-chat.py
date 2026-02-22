from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate
from llms import llm

class ChatSession:
    def __init__(self, llm):
        self.llm = llm
        self.store = {}

    def get_history(self, session_id):
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        return self.store[session_id]

    def chat(self, session_id, user_input):
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful assistant."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
        ])
        chain = prompt | self.llm
        wrapped = RunnableWithMessageHistory(
            chain,
            self.get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
        )
        config = {"configurable": {"session_id": session_id}}
        return wrapped.invoke({"input": user_input}, config=config)


def main():
    chat_session = ChatSession(llm)
    response = chat_session.chat("123", "Hi, I'm Gemini!")
    print(f"AI: {response.content}")
    response = chat_session.chat("123", "What is my name?")
    print(f"AI: {response.content}") 
    response = chat_session.chat("123", "What was my first message?")
    print(f"AI: {response.content}") 

    print("\n📝 Memory Contents:")
    chat_history = chat_session.get_history("123")
    for msg in chat_history.messages:
        print(f"{msg.__class__.__name__}: {msg.content}")

if __name__ == "__main__":
    main()
