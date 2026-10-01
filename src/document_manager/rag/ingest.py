from langchain_core.documents import Document as LCDocument

from document_manager.models import Document
from document_manager.rag.chunker import create_chunk
from document_manager.rag.embeder import create_embeddings


def _to_langchain_docs(documents: list[Document]) -> list[LCDocument]:
    return [
        LCDocument(
            page_content=doc.context,
            metadata={"document_id": doc.id, "name": doc.name},
        )
        for doc in documents
    ]


def process_document(documents: list[Document]) -> int:
    lc_docs = _to_langchain_docs(documents)
    chunks = create_chunk(lc_docs)
    vector_db = create_embeddings(chunks)
    return vector_db._collection.count()

