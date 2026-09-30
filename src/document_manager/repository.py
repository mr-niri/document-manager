import sqlite3

from document_manager.models import Document


def add_document(conn: sqlite3.Connection, doc: Document) -> Document:
    conn.execute(
        "INSERT INTO documents (id, name, context) VALUES (?, ?, ?)",
        (doc.id, doc.name, doc.context),
    )
    conn.commit()
    return doc
