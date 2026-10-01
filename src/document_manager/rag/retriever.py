from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from document_manager.models import Document
import os
from dotenv import load_dotenv
load_dotenv(override=True)

embeddings = OpenAIEmbeddings(
    model=os.getenv("DEFAULT_EMBEDDING_MODEL"),
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1",
)
RETRIEVAL_K = int(os.getenv("DEFAULT_RETRIEVAL_K"))

vectorstore = Chroma(persist_directory=os.getenv("VECTOR_DB_NAME"), embedding_function=embeddings)
retriever = vectorstore.as_retriever()

def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents for a question.
    """
    return retriever.invoke(question, k=RETRIEVAL_K)
