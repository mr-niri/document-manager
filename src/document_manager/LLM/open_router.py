from openai import OpenAI

class OpenRouter():
    def __init__(
        self,
        api_key: str,
        system_prompt: str = None,
        model: str=None,
        base_url:str=None,
        effort:str="low"
    ):
        self.api_key = api_key
        self.system_prompt = system_prompt
        self.model = model
        self.base_url=base_url
        self.effort=effort
        self.openai = OpenAI(api_key=api_key,base_url=base_url)
    
    def __stream_chat(self, messages):
        stream_response = self.openai.chat.completions.create(
            model=self.model,
            messages=messages,
            reasoning_effort=self.effort,
            stream=True,
        )
        response = ""
        for chunk in stream_response:
            response += chunk.choices[0].delta.content or ""
        return response

    def __not_stream_chat(self, messages):
        response = self.openai.chat.completions.create(
            model=self.model,
            messages=messages,
            reasoning_effort=self.effort,
        )
        return response.choices[0].message.content

    def chat(self, prompt, history, is_stream=False):
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

        user_content = prompt
        if history:
            user_content = f"{history}\n\n{prompt}"
        messages.append({"role": "user", "content": user_content})

        if is_stream:
            return self.__stream_chat(messages)

        return self.__not_stream_chat(messages)

