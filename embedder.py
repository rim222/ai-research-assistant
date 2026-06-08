from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
import hashlib


# Use a lightweight local embedding model (no API key needed)
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def get_embeddings():
    """Load the sentence-transformer embedding model."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vectorstore(chunks: list, collection_name: str = "docs") -> Chroma:
    """
    Embed chunks and store them in a local ChromaDB collection.
    Returns the Chroma vectorstore.
    """
    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
    )
    return vectorstore


def get_retriever(vectorstore: Chroma, k: int = 4):
    """Return a retriever that fetches the top-k most relevant chunks."""
    return vectorstore.as_retriever(search_kwargs={"k": k})


def make_collection_name(filename: str) -> str:
    """Create a safe, unique ChromaDB collection name from a filename."""
    safe = hashlib.md5(filename.encode()).hexdigest()[:12]
    return f"doc_{safe}"