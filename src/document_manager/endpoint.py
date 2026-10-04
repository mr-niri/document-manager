from fastapi import APIRouter, Depends, Request,BackgroundTasks
from http import HTTPStatus
from pydantic import BaseModel
from starlette.responses import Response
from document_manager.LLM.open_router import OpenRouter
from document_manager.models import Document, DocumentCreate, ChatRequest, Session,ChatMessage
from document_manager import repository
from document_manager.rag.ingest import process_document
from document_manager.rag.vectors import get_vector_points

import json
import sqlite3

router = APIRouter()


def get_ai(request: Request) -> OpenRouter:
    return request.app.state.ai


def get_db(request: Request) -> sqlite3.Connection:
    return request.app.state.db


def _update_history(previous: str | None, prompt: str, reply: str) -> str:
    parts = []
    if previous:
        parts.append(previous)
    parts.append(prompt)
    parts.append(reply)
    return "\n\n".join(parts)

@router.post('/sessions')
def create_sessions(
    db:sqlite3.Connection=Depends(get_db)
    ) -> Response:
    return repository.create_session(db)

@router.get('/sessions')
def get_sessions(db:sqlite3.Connection=Depends(get_db))->list[Session]:
    return repository.get_sessions(db)

@router.delete("/sessions/{session_id}")
def delete_sessions(session_id:str,db:sqlite3.Connection=Depends(get_db))-> Session:
    return repository.delete_sessions(db,session_id)

@router.post("/chat")
def chat(
    request: ChatRequest,
    background_task: BackgroundTasks,
    ai: OpenRouter = Depends(get_ai),
    db: sqlite3.Connection = Depends(get_db),
) -> Response:
    background_task.add_task(
        repository.add_message,
        db,
        ChatMessage(
            id="",
            session_id=request.session_id,
            role="user",
            content=request.prompt,
            metadata="{}",
            created_at="",
        ),
    )
    reply = ai.chat(prompt=request.prompt, history=request.history)
    background_task.add_task(
        repository.add_message,
        db,
        ChatMessage(
            id="",
            session_id=request.session_id,
            role="assistant",
            content=reply,
            metadata="{}",
            created_at="",
        ),
    )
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

@router.get("/documents")
def list_documents(
    db: sqlite3.Connection = Depends(get_db),
) -> list[Document]:
    return repository.get_document(db, None)

@router.post("/documents")
def add_document(
    body: DocumentCreate,
    db: sqlite3.Connection = Depends(get_db),
) -> Document:
    return repository.add_document(db, body)

@router.get("/documents/{document_id}")
def get_document(
    document_id: str,
    db: sqlite3.Connection = Depends(get_db),
) -> Document:
    return repository.get_document(db, document_id)

@router.delete("/documents/{document_id}")
def delete_document(
    document_id: str,
    db: sqlite3.Connection = Depends(get_db),
) -> Document:
    return repository.delete_document(db, document_id)

@router.post("/rag/create-chunk")
def create_chunk(db: sqlite3.Connection = Depends(get_db)):
    documents = repository.get_document(db, None)
    counts = process_document(documents)
    return Response(
        content=json.dumps({"message": counts}),
        status_code=HTTPStatus.OK,
        media_type="application/json",
    )


@router.get("/rag/vectors")
def list_vectors():
    return Response(
        content=json.dumps(get_vector_points()),
        status_code=HTTPStatus.OK,
        media_type="application/json",
    )
