# Database Q&A Chatbot

A RAG (Retrieval-Augmented Generation) chatbot that lets you ask questions about any PDF document or webpage. Built with LangChain, ChromaDB, and GPT-4o.

## How It Works

1. **Ingest** — loads a PDF or URL, splits it into chunks, embeds them with OpenAI, and stores them in a local ChromaDB vector store
2. **Chat** — retrieves the top-4 most relevant chunks for each question and passes them to GPT-4o, with a 5-message sliding-window memory so follow-up questions have context
3. **Sources** — every answer shows which document(s) it was drawn from

## Setup

**Prerequisites:** Python 3.13+, [uv](https://docs.astral.sh/uv/)

```bash
# Install dependencies
uv sync

# Create a .env file with your OpenAI key
echo OPENAI_API_KEY=sk-... > .env
```

## Usage

### Ingest a new document

```bash
# From a PDF file
uv run python database_chatbot.py mysql-ai-9.7-en.a4.pdf

# From a URL
uv run python database_chatbot.py https://example.com/some-page
```

This chunks and embeds the document into `./chroma_db/`. You only need to do this once per document.

### Chat against an existing vector store

```bash
uv run python database_chatbot.py
```

Type your questions at the `User:` prompt. Enter `quit`, `exit`, or `q` to stop.

### Example session

```
User: What is the InnoDB buffer pool?

Bot: The InnoDB buffer pool is a memory area that caches table and index data...
[Sources: mysql-ai-9.7-en.a4.pdf]

User: How do I tune its size?

Bot: You can configure it with innodb_buffer_pool_size...
[Sources: mysql-ai-9.7-en.a4.pdf]
```

## Project Structure

```
mini_db_qna/
├── database_chatbot.py   # main script (ingest + chat)
├── chroma_db/            # persisted vector store (auto-created)
├── pyproject.toml        # dependencies
└── .env                  # OPENAI_API_KEY (not committed)
```

## Tech Stack

| Component | Library |
|---|---|
| LLM | `gpt-4o` via `langchain-openai` |
| Embeddings | `text-embedding-3-small` via OpenAI |
| Vector store | ChromaDB (local, persisted) |
| PDF loader | `pypdf` via `langchain-community` |
| Web loader | `WebBaseLoader` via `langchain-community` |
| Memory | `ConversationBufferWindowMemory` (k=5) |
| Retrieval chain | `ConversationalRetrievalChain` |
