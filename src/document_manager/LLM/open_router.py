import json
import urllib.request
from .base_llm import AIPlatform

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"


class OpenRouter(AIPlatform):
    def __init__(
        self,
        api_key: str,
        system_prompt: str = None,
        model: str = DEFAULT_MODEL,
    ):
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.model = model

    def chat(self, prompt, history):
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        user_content = prompt
        if history:
            user_content = f"{history}\n\n{prompt}"
        messages.append({"role": "user", "content": user_content})

        payload = json.dumps(
            {
                "model": self.model,
                "messages": messages,
            }
        ).encode("utf-8")

        request = urllib.request.Request(
            OPENROUTER_URL,
            data=payload,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with urllib.request.urlopen(request) as response:
            data = json.loads(response.read().decode("utf-8"))

        return data["choices"][0]["message"]["content"]
