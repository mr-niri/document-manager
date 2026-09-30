from pydantic import BaseModel


class Document(BaseModel):
    id: str
    name: str
    context: str


class DocumentCreate(BaseModel):
    name: str
    context: str


class ChatRequest(BaseModel):
    prompt: str
    history: str | None = None
