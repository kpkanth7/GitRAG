# GitRAG

I built this project to make it easy to chat with a GitHub repo instead of manually jumping across files. Paste a repo URL, let the app index the code, and ask questions about how the project works.

It supports public repos by default and private repos when a read-only GitHub token is added.

## What It Does

- Reads a GitHub repo with `gitingest`.
- Splits the repo into searchable chunks.
- Uses local embeddings for semantic search.
- Combines FAISS vector search with BM25 keyword search.
- Sends only the most relevant repo snippets to a Hugging Face hosted model.
- Answers with source snippets so the response is easier to verify.

## Why This Is Better Than A Basic RAG Demo

- No OpenAI API key required.
- Works with hosted open models through Hugging Face.
- Supports public and private GitHub repos.
- Uses hybrid retrieval instead of plain vector search only.
- Keeps the app simple: one Streamlit file, one env file, and small setup docs.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add tokens in `.env`:

```bash
HF_TOKEN="hf_your_token_here"
GITHUB_TOKEN="github_pat_your_token_here"
```

`HF_TOKEN` is required for the AI answer. `GITHUB_TOKEN` is only needed for private GitHub repos.

Token setup:

- Hugging Face: [`docs/huggingface-token-setup.md`](docs/huggingface-token-setup.md)
- GitHub: [`docs/github-token-setup.md`](docs/github-token-setup.md)

## Run

```bash
streamlit run app.py
```


## How To Use

1. Paste a GitHub repo URL.
2. Click **Load repository**.
3. Ask questions about the repo.

Good questions to try:

- What is the aim of this project?
- Which files should I read first?
- How do I run this repo?
- Explain the architecture.
- What are the main modules?
- What seems missing or untested?

## Config

```bash
HF_CHAT_MODEL="openai/gpt-oss-20b:fastest"
EMBEDDING_MODEL="BAAI/bge-small-en-v1.5"
```

Other chat model options in the app:

- `Qwen/Qwen3-30B-A3B-Instruct-2507:fastest`
- `Qwen/Qwen3-4B-Instruct-2507:fastest`

Optional embedding upgrade:

```bash
EMBEDDING_MODEL="Qwen/Qwen3-Embedding-0.6B"
```

## Notes

The first repo load can take longer because the embedding model downloads locally and the repo index is built. After that, Streamlit caching makes repeat usage faster.
