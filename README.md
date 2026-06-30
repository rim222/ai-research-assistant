# 🔬 AI Research Assistant

A Streamlit app that lets you upload a PDF and ask questions about its content, powered by **Groq LLM** and **RAG** (Retrieval-Augmented Generation).

## Features

- 📄 Upload any PDF document
- 🧠 Automatic chunking and embedding with `sentence-transformers`
- 🔍 Semantic search via ChromaDB vector store
- 💬 Conversational Q&A powered by Groq (Llama 3.1)

## Tech Stack

- [Streamlit](https://streamlit.io/) — UI
- [LangChain](https://www.langchain.com/) — RAG pipeline
- [Groq](https://groq.com/) — LLM inference (Llama 3.1 8B)
- [HuggingFace](https://huggingface.co/) — Local embeddings (`all-MiniLM-L6-v2`)
- [ChromaDB](https://www.trychroma.com/) — Vector store

## Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/ai-research-assistant.git
cd ai-research-assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file at the root:

```
GROQ_API_KEY=your_groq_api_key_here
```

Get a free Groq API key at [console.groq.com](https://console.groq.com).

### 5. Run the app

```bash
streamlit run app.py
```

## Project Structure

```
ai-research-assistant/
├── app.py               # Main Streamlit app
├── rag/
│   ├── loader.py        # PDF loading and chunking
│   ├── embedder.py      # Embeddings and vector store
│   └── chain.py         # RAG chain with Groq LLM
├── requirements.txt
└── .env                 # Your API keys (not committed)
```
