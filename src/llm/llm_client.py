"""Step 7 - LLM: send the prompt to any OpenAI-compatible endpoint (Ollama, Mistral, OpenAI...)."""
import os

from openai import OpenAI


class LLMClient:
    def __init__(self, base_url: str, model: str):
        # Ollama ignores the key, but the client requires a non-empty value
        self.client = OpenAI(base_url=base_url, api_key=os.getenv("LLM_API_KEY") or "not-needed")
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,  # factual answers, no creativity
        )
        return response.choices[0].message.content
