from document_manager.models import Document
def chunk_for_context(documents:list[Document]) -> str:
    return "\n\n".join([f"chunk {i+1}:\n{doc.page_content}" for i, doc in enumerate(documents)])
