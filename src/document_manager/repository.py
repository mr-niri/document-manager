import sqlite3
import uuid
from datetime import datetime
from document_manager.models import Document, DocumentCreate, Session, ChatMessage, ChatMessageCreate

def create_session(conn:sqlite3.Connection)->Session:
    time=datetime.now().isoformat()
    _session=Session(id=str(uuid.uuid4()), title="Without title",created_at=time,updated_at=time)
    conn.execute(
        "INSERT INTO chat_sessions (id, title , created_at, updated_at) VALUES (?,?,?,?)",
        (_session.id,_session.title,_session.created_at,_session.updated_at)
    )
    conn.commit()
    return _session
    
def get_sessions(conn:sqlite3.Connection)->list[Session]:
    rows=conn.execute("SELECT * FROM chat_sessions").fetchall()
    return [Session(**dict(row)) for row in rows]

def delete_sessions(conn:sqlite3.Connection,id:str)-> Session:
    conn.execute("DELETE FROM chat_sessions WHERE id= ?",(id,))
    conn.commit()
    return Session(id=id,title="",created_at="", updated_at="")

def add_document(conn: sqlite3.Connection, doc: DocumentCreate) -> Document:
    document = Document(id=str(uuid.uuid4()), name=doc.name, context=doc.context)
    conn.execute(
        "INSERT INTO documents (id, name, context) VALUES (?, ?, ?)",
        (document.id, document.name, document.context),
    )
    conn.commit()
    return document

def get_document(conn: sqlite3.Connection, id: str | None) -> Document | list[Document]:
    if not id:
        rows = conn.execute("SELECT * FROM documents").fetchall()
        return [Document(**dict(row)) for row in rows]
    row = conn.execute(
        "SELECT * FROM documents WHERE id = ?",
        (id,),
    ).fetchone()
    if row is None:
        # raise HTTPException or return None — your choice
        raise ValueError(f"Document {id} not found")
    return Document(**dict(row))

def delete_document(conn: sqlite3.Connection, id: str) -> Document:
    conn.execute("DELETE FROM documents WHERE id = ?", (id,))
    conn.commit()
    return Document(id=id, name="", context="")

def add_message(conn: sqlite3.Connection, chat_message: ChatMessageCreate) -> ChatMessage:
    _chat_message = ChatMessage(
        id=str(uuid.uuid4()),
        session_id=chat_message.session_id,
        role=chat_message.role,
        content=chat_message.content,
        metadata=chat_message.metadata,
        created_at=datetime.now().isoformat(),
    )
    conn.execute(
        "INSERT INTO chat_messages (id, session_id, role, content, metadata, created_at) VALUES (?, ?, ?, ?, ?, ?)",
        (
            _chat_message.id,
            _chat_message.session_id,
            _chat_message.role,
            _chat_message.content,
            _chat_message.metadata,
            _chat_message.created_at,
        ),
    )
    conn.commit()
    return _chat_message

def get_messages(conn: sqlite3.Connection, session_id: str) -> list[ChatMessage]:
    rows = conn.execute(
        "SELECT * FROM chat_messages WHERE session_id = ? ORDER BY created_at ASC",
        (session_id,),
    ).fetchall()
    return [ChatMessage(**dict(row)) for row in rows]

