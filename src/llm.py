import os
from openai import OpenAI
from src.config import LLM_BASE, GEN_MODEL

_client = OpenAI(base_url=LLM_BASE, api_key=os.getenv("OPENAI_API_KEY", "lm-studio"))


def chat(messages, model=GEN_MODEL, temperature=0.2, max_tokens=1024):
    r = _client.chat.completions.create(
        model=model, 
        messages=messages, 
        temperature=temperature,
        max_tokens=max_tokens
    )
    return r.choices[0].message.content
