from fastapi import APIRouter, Depends, Request
from http import HTTPStatus
from pydantic import BaseModel
from starlette.responses import Response
from document_manager.LLM.open_router import OpenRouter
import json

router = APIRouter()


class Document(BaseModel):
    name: str
    id: str
    context: str


class ChatRequest(BaseModel):
    prompt: str
    history: str | None = None


def get_ai(request: Request) -> OpenRouter:
    return request.app.state.ai


def _update_history(previous: str | None, prompt: str, reply: str) -> str:
    parts = []
    if previous:
        parts.append(previous)
    parts.append(prompt)
    parts.append(reply)
    return "\n\n".join(parts)


@router.post("/chat")
def chat(
    request: ChatRequest,
    ai: OpenRouter = Depends(get_ai),
) -> Response:
    reply = ai.chat(prompt=request.prompt, history=request.history)
    history = _update_history(request.history, request.prompt, reply)
    return Response(
        content=json.dumps({"message": reply, "history": history}),
        status_code=HTTPStatus.OK,
        media_type="application/json",
    )

@router.get("/chat")
def chat_info():
    return Response(
        content=json.dumps({"message": "send post!"}),
        status_code=HTTPStatus.OK,
        media_type="application/json",
    )

@router.post('/document')
def add_document(
    request:Document
) -> Response:
    return request
