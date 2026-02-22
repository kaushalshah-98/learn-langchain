"""Shared LLM instance for use across simple-chat, main, and graph."""
import os

from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()

model = os.getenv("LLM_MODEL", "smollm2:135m")
temperature = float(os.getenv("LLM_TEMPERATURE", "0.6"))

smoll2_llm = ChatOllama(model=model, temperature=temperature)