from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import hashlib


def get_embeddings():
    """Use a local embedding model — no API key needed."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
    )


def build_vectorstore(chunks: list, collection_name: str = "docs") -> Chroma:
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )
    return vectorstore


def get_retriever(vectorstore: Chroma, k: int = 4):
    return vectorstore.as_retriever(search_kwargs={"k": k})


def make_collection_name(filename: str) -> str:
    safe = hashlib.md5(filename.encode()).hexdigest()[:12]
    return f"doc_{safe}"