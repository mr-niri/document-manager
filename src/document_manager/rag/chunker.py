from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunk(documents):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=200)
    chunks = text_splitter.split_documents(documents)
    return chunks    