from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from document_manager.models import Document
import os
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(override=True)

DB_NAME = str(Path(__file__).parent.parent /os.getenv("VECTOR_DB_NAME"))

embeddings = OpenAIEmbeddings(
    model=os.getenv("DEFAULT_EMBEDDING_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)
RETRIEVAL_K = int(os.getenv("DEFAULT_RETRIEVAL_K", "10"))

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    return retriever.invoke(question)
