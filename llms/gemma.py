"""Shared LLM instance for use across simple-chat, main, and graph."""
import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

model = os.getenv("LLM_MODEL", "gemma3:4b")
temperature = float(os.getenv("LLM_TEMPERATURE", "0.6"))

gemma_llm = ChatOllama(model=model, temperature=temperature)
