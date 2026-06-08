from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os


PROMPT_TEMPLATE = """You are a helpful AI research assistant. Use the following retrieved context
from the uploaded document to answer the user's question accurately.

If the answer is not found in the context, say: I could not find that information in the document.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain(retriever):
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,
    )

    prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain, None


def ask(chain, question: str) -> dict:
    answer = chain.invoke(question)
    return {
        "answer": answer,
        "sources": [],
    }