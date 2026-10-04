from pydantic import BaseModel
from typing import Literal


class Document(BaseModel):
    id: str
    name: str
    context: str


class DocumentCreate(BaseModel):
    name: str
    context: str


class PdfParseResult(BaseModel):
    name: str
    context: str


class ChatRequest(BaseModel):
    prompt: str
    session_id: str

class Session(BaseModel):
    id:str
    title:str
    created_at:str
    updated_at:str

class ChatMessageCreate(BaseModel):
    session_id: str
    role: Literal["system", "user", "assistant"]
    content: str
    metadata: str = "{}"


class ChatMessage(BaseModel):
    id: str
    session_id: str
    role: Literal["system", "user", "assistant"]
    content: str
    metadata: str
    created_at: str