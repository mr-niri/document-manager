import json
import urllib.request
from .base_llm import AIPlatform
from openai import OpenAI

# stream = openai.chat.completions.create(model=MODEL_GPT, messages=messages,stream=True)

class OpenRouter():
    def __init__(
        self,
        api_key: str,
        system_prompt: str = None,
        model: str=None,
        base_url:str=None,
    ):
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.model = model
        self.base_url=base_url

        self.openai = OpenAI(api_key=api_key,base_url=base_url)

        

    def chat(self, prompt, history):
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        user_content = prompt
        if history:
            user_content = f"{history}\n\n{prompt}"
        messages.append({"role": "user", "content": user_content})

        response=self.openai.chat.completions.create(model=self.model,messages=messages)


        return response.choices[0].message.content
