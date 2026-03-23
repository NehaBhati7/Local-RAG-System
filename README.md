# 📚 Local RAG System (Retrieval-Augmented Generation)

A fully **offline** Retrieval-Augmented Generation (RAG) pipeline that lets you query your own `.txt` documents using a local LLM — no cloud APIs required.

Built with:
- 🔍 **FAISS** — fast vector similarity search
- 🤗 **HuggingFace Embeddings** (`all-MiniLM-L6-v2`) — local sentence embeddings
- 🦙 **Ollama** (`llama3.2:3b`) — local LLM inference
- 🔗 **LangChain** — RAG orchestration

---

## 📁 Project Structure

```
rag/
├── docs/               # Place your .txt knowledge base files here
├── db/                 # ChromaDB vector store (auto-generated)
├── faiss_index/        # FAISS index files (auto-generated after ingest)
│   ├── index.faiss
│   └── index.pkl
├── ingest.py           # Ingest & index documents from docs/
├── query.py            # Interactive Q&A loop against the index
├── .env                # Environment variables (optional)
└── requirements.txt    # Python dependencies
```

---

## ⚙️ Prerequisites

1. **Python 3.9+**
2. **Ollama** installed and running locally  
   → Download: https://ollama.com  
   → Pull the model: `ollama pull llama3.2:3b`

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/your-username/rag.git
cd rag
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your documents

Place your `.txt` files inside the `docs/` folder.

### 5. Ingest (index) the documents

```bash
python ingest.py
```

This will:
- Load all `.txt` files from `docs/`
- Split them into overlapping chunks (1000 chars, 200 overlap)
- Generate embeddings using `all-MiniLM-L6-v2`
- Save a FAISS index to `faiss_index/`

### 6. Query the knowledge base

```bash
python query.py
```

You will get an interactive prompt. Type your question and press Enter. Type `exit` to quit.

---

## 🧠 How It Works

```
docs/*.txt  →  [ingest.py]  →  FAISS Index
                                    ↓
User Question  →  [query.py]  →  Retriever (top-5 chunks)
                                    ↓
                              Ollama LLM (llama3.2:3b)
                                    ↓
                               Final Answer
```

1. **Ingestion**: Documents are loaded, split into chunks, embedded, and saved as a FAISS vector index.
2. **Querying**: The user's question is embedded, the top-5 most relevant chunks are retrieved from FAISS, and the LLM generates an answer using only those chunks as context.

---

## 🔒 Privacy

All processing is **100% local**. No data is sent to any external server.

---

## 📦 Dependencies

See [`requirements.txt`](requirements.txt) for the full list.

---

## 📝 License

MIT License — feel free to use and modify.
