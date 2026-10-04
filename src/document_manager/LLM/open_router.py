from openai import OpenAI
from document_manager.rag.retriever import fetch_context
from document_manager.helper.chunk_for_context import chunk_for_context
from document_manager.models import ChatMessage
LINE_SEPARATOR="--------------------------------------------------"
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

    def chat(self, prompt, history:ChatMessage, is_stream=False):
        formatted_context=chunk_for_context(fetch_context(prompt))
        print(formatted_context)

        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})

       
        if len(history):
            messages.extend([
                {"role":cht.role,"content":cht.content} for cht in history
            ])

        messages.append({"role": "user", "content": f"[RETRIEVED CONTEXT FROM CHROMADB] \n{formatted_context}\n\n {LINE_SEPARATOR}\n\n [CURRENT USER QUESTION] \n {prompt} "})
        if is_stream:
            return self.__stream_chat(messages)

        return self.__not_stream_chat(messages)
