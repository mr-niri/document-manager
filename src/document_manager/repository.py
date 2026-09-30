import sqlite3
import uuid

from document_manager.models import Document, DocumentCreate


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