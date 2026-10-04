from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, BackgroundTasks
from http import HTTPStatus
from pathlib import Path
from starlette.responses import Response
from document_manager.LLM.open_router import OpenRouter
from document_manager.models import Document, DocumentCreate, PdfParseResult, ChatRequest, Session, ChatMessage
from document_manager import repository
from document_manager.rag.ingest import process_document
from document_manager.rag.vectors import get_vector_points
from document_manager.helper.enqueue_message import enqueue_message
import json
import sqlite3
import tempfile
import pymupdf4llm

router = APIRouter()


def get_ai(request: Request) -> OpenRouter:
    return request.app.state.ai


def get_db(request: Request) -> sqlite3.Connection:
    return request.app.state.db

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

@router.get("/sessions/{session_id}/chats")
def get_chat(session_id:str, conn:sqlite3.Connection=Depends(get_db))->list[ChatMessage]:
    return repository.get_messages(conn,session_id)
    
@router.post("/chat")
def chat(
    request: ChatRequest,
    background_task: BackgroundTasks,
    ai: OpenRouter = Depends(get_ai),
    db: sqlite3.Connection = Depends(get_db),
) -> Response:
    history=repository.get_messages(db,session_id=request.session_id)
    print(history)
    reply = ai.chat(prompt=request.prompt, history=history)
    enqueue_message(background_task, db, request.session_id, "user", request.prompt)
    enqueue_message(background_task, db, request.session_id, "assistant", reply)

    return Response(
        content=json.dumps({"message": reply}),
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


@router.post("/documents/parse-pdf")
async def parse_pdf(file: UploadFile = File(...)) -> PdfParseResult:
    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Only PDF files are supported",
        )

    name = Path(filename).stem or "Untitled document"
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=HTTPStatus.BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
            tmp.write(content)
            tmp.flush()
            markdown_text = pymupdf4llm.to_markdown(tmp.name)
    except Exception as exc:
        raise HTTPException(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
            detail=f"Failed to parse PDF: {exc}",
        ) from exc

    return PdfParseResult(name=name, context=markdown_text or "")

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
