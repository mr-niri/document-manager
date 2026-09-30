import google.generativeai as gemini
from .base_llm import AIPlatform

class Gemini(AIPlatform):
    def __init__(self,api_key:str,system_prompt:str=None):
        self.api_key=api_key
        self.system_prompt=system_prompt

        gemini.configure(api_key=self.api_key)

        self.model = gemini.GenerativeModel("models/gemini-3.8-flash")

    def chat(self, prompt,history):
        if self.system_prompt:
            prompt = f"{self.system_prompt}\n\n{prompt}"
        if history:
             prompt = f"{history}\n\n{prompt}"
        
        response = self.model.generate_content(prompt)
        return response.text
