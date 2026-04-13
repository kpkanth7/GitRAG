import hashlib
import os
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple
from urllib.parse import urlparse

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv

# GitIngest logs the underlying clone command at INFO level, which can include
# auth headers when private repo tokens are used.
os.environ.setdefault("LOG_LEVEL", "WARNING")

from gitingest import ingest
from huggingface_hub import InferenceClient
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


load_dotenv()

DEFAULT_CHAT_MODEL = os.getenv("HF_CHAT_MODEL", "openai/gpt-oss-20b:fastest")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
DEFAULT_TOP_K = 6
MAX_FILE_SIZE_BYTES = 500_000
MAX_CONTEXT_CHARS = 12_000
MAX_REPO_CONTENT_CHARS = 5_000_000

SUPPORTED_INCLUDE_PATTERNS = {
    "README",
    "README.*",
    "LICENSE",
    "LICENSE.*",
    "NOTICE",
    "NOTICE.*",
    "Dockerfile",
    "Dockerfile.*",
    "Makefile",
    "Procfile",
    ".gitignore",
    "*.py",
    "*.md",
    "*.mdx",
    "*.txt",
    "*.ipynb",
    "*.js",
    "*.jsx",
    "*.ts",
    "*.tsx",
    "*.json",
    "*.yaml",
    "*.yml",
    "*.toml",
    "*.ini",
    "*.cfg",
    "*.css",
    "*.html",
    "*.sh",
    "*.sql",
}

EXCLUDE_PATTERNS = {
    ".git/**",
    ".venv/**",
    "venv/**",
    "node_modules/**",
    "dist/**",
    "build/**",
    ".next/**",
    ".cache/**",
    "__pycache__/**",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.pdf",
    "*.zip",
    "*.tar",
    "*.gz",
    "*.lock",
}

CHAT_MODEL_OPTIONS = [
    "openai/gpt-oss-20b:fastest",
    "Qwen/Qwen3-30B-A3B-Instruct-2507:fastest",
    "Qwen/Qwen3-4B-Instruct-2507:fastest",
]


class GitHubRAGError(Exception):
    """User-facing error for repository ingestion and RAG operations."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    path: str
    text: str
    start_line: int
    end_line: int


@dataclass
class RepoIndex:
    repo_url: str
    repo_name: str
    summary: str
    tree: str
    chunks: List[Chunk]
    faiss_index: faiss.IndexFlatIP
    bm25_index: BM25Okapi
    tokenized_chunks: List[List[str]]
    embeddings: np.ndarray


def validate_github_url(url: str) -> str:
    parsed = urlparse(url.strip())
    if parsed.scheme not in {"https", "http"} or parsed.netloc.lower() != "github.com":
        raise GitHubRAGError("Enter a public GitHub repository URL like https://github.com/owner/repo.")

    path_parts = [part for part in parsed.path.split("/") if part]
    if len(path_parts) < 2:
        raise GitHubRAGError("The URL needs both an owner and a repository name.")

    owner, repo = path_parts[0], path_parts[1].removesuffix(".git")
    if not owner or not repo:
        raise GitHubRAGError("The URL needs both an owner and a repository name.")

    return f"https://github.com/{owner}/{repo}"


def get_repo_name(repo_url: str) -> str:
    path_parts = [part for part in urlparse(repo_url).path.split("/") if part]
    return f"{path_parts[0]}/{path_parts[1].removesuffix('.git')}"


@st.cache_data(show_spinner=False, persist="disk")
def ingest_public_repo(repo_url: str) -> Tuple[str, str, str]:
    github_token = os.getenv("GITHUB_TOKEN") or None
    summary, tree, content = ingest(
        repo_url,
        max_file_size=MAX_FILE_SIZE_BYTES,
        include_patterns=SUPPORTED_INCLUDE_PATTERNS,
        exclude_patterns=EXCLUDE_PATTERNS,
        include_gitignored=False,
        include_submodules=False,
        token=github_token,
        output=None,
    )

    if not summary or not tree or not content:
        raise GitHubRAGError("GitIngest returned an empty digest. Try a smaller public repository.")

    if len(content) > MAX_REPO_CONTENT_CHARS:
        raise GitHubRAGError(
            "This repository is too large for the demo index. Try a smaller repo or tighten the file filters."
        )

    return summary, tree, content


@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def parse_gitingest_content(content: str) -> List[Tuple[str, str]]:
    pattern = re.compile(
        r"={8,}\s*\nFile:\s*(?P<path>.+?)\s*\n={8,}\s*\n(?P<body>.*?)(?=\n={8,}\s*\nFile:\s*|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    files = []
    for match in pattern.finditer(content):
        path = match.group("path").strip()
        body = match.group("body").strip()
        if body:
            files.append((path, body))

    if files:
        return files

    return [("repository-digest.md", content)]


def chunk_text(path: str, text: str, max_chars: int = 1800, overlap_lines: int = 8) -> List[Chunk]:
    lines = text.splitlines()
    chunks: List[Chunk] = []
    start = 0

    while start < len(lines):
        end = start
        char_count = 0

        while end < len(lines) and char_count + len(lines[end]) + 1 <= max_chars:
            char_count += len(lines[end]) + 1
            end += 1

        if end == start:
            end += 1

        chunk_lines = lines[start:end]
        chunk_body = "\n".join(chunk_lines).strip()
        if chunk_body:
            chunk_id = hashlib.sha1(f"{path}:{start}:{end}:{chunk_body}".encode("utf-8")).hexdigest()[:12]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    path=path,
                    text=chunk_body,
                    start_line=start + 1,
                    end_line=end,
                )
            )

        if end >= len(lines):
            break
        start = max(end - overlap_lines, start + 1)

    return chunks


def build_chunks(content: str) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path, body in parse_gitingest_content(content):
        chunks.extend(chunk_text(path, body))

    if not chunks:
        raise GitHubRAGError("No readable text chunks were found in the repository digest.")

    return chunks


def tokenize(text: str) -> List[str]:
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+", text.lower())


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    embeddings = embeddings.astype("float32")
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms[norms == 0] = 1
    return embeddings / norms


@st.cache_resource(show_spinner=False)
def build_repo_index(repo_url: str, embedding_model_name: str) -> RepoIndex:
    normalized_url = validate_github_url(repo_url)
    summary, tree, content = ingest_public_repo(normalized_url)
    chunks = build_chunks(content)

    embedding_model = load_embedding_model(embedding_model_name)
    embeddings = embedding_model.encode(
        [chunk.text for chunk in chunks],
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    embeddings = normalize_embeddings(embeddings)

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)

    tokenized_chunks = [tokenize(f"{chunk.path}\n{chunk.text}") for chunk in chunks]
    bm25_index = BM25Okapi(tokenized_chunks)

    return RepoIndex(
        repo_url=normalized_url,
        repo_name=get_repo_name(normalized_url),
        summary=summary,
        tree=tree,
        chunks=chunks,
        faiss_index=faiss_index,
        bm25_index=bm25_index,
        tokenized_chunks=tokenized_chunks,
        embeddings=embeddings,
    )


def reciprocal_rank_fusion(rankings: Iterable[List[int]], rank_constant: int = 60) -> List[Tuple[int, float]]:
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (rank_constant + rank + 1)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def retrieve(index: RepoIndex, query: str, top_k: int, embedding_model_name: str) -> List[Tuple[Chunk, float]]:
    embedding_model = load_embedding_model(embedding_model_name)
    query_embedding = embedding_model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    query_embedding = normalize_embeddings(query_embedding)

    semantic_k = min(max(top_k * 3, top_k), len(index.chunks))
    _, semantic_indices = index.faiss_index.search(query_embedding, semantic_k)
    semantic_ranking = [int(idx) for idx in semantic_indices[0] if idx >= 0]

    bm25_scores = index.bm25_index.get_scores(tokenize(query))
    bm25_ranking = np.argsort(bm25_scores)[::-1][:semantic_k].tolist()

    fused = reciprocal_rank_fusion([semantic_ranking, bm25_ranking])
    return [(index.chunks[idx], score) for idx, score in fused[:top_k]]


def build_context(repo_index: RepoIndex, retrieved: List[Tuple[Chunk, float]]) -> str:
    context_parts = []
    total_chars = 0

    for rank, (chunk, score) in enumerate(retrieved, start=1):
        header = f"[Source {rank}] {chunk.path}:{chunk.start_line}-{chunk.end_line} (score={score:.4f})"
        body = f"{header}\n{chunk.text}"
        if total_chars + len(body) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(body)
        total_chars += len(body)

    return "\n\n---\n\n".join(context_parts)


def system_prompt(repo_index: RepoIndex) -> str:
    return (
        "You are a careful AI engineering assistant answering questions about a GitHub repository. "
        "Use only the provided repository context and source snippets. "
        "If the answer is not in the context, say you do not have enough information. "
        "Cite relevant sources using the format [Source N]. "
        "Be concise, accurate, and useful for a developer.\n\n"
        f"Repository: {repo_index.repo_name}\n"
        f"Repository summary:\n{repo_index.summary}\n\n"
        f"Repository tree:\n{repo_index.tree[:4000]}"
    )


def user_prompt(question: str, context: str) -> str:
    return (
        "Repository context:\n"
        f"{context}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer with source citations. If the context is insufficient, say so directly."
    )


def chat_model_candidates(model: str) -> List[str]:
    candidates = [model]
    if ":" in model:
        base_model = model.rsplit(":", maxsplit=1)[0]
        if base_model and base_model not in candidates:
            candidates.append(base_model)
    return candidates


def stream_chat_response(
    client: InferenceClient,
    model: str,
    repo_index: RepoIndex,
    question: str,
    context: str,
):
    messages = [
        {"role": "system", "content": system_prompt(repo_index)},
        {"role": "user", "content": user_prompt(question, context)},
    ]

    last_error: Optional[Exception] = None
    for model_candidate in chat_model_candidates(model):
        try:
            stream = client.chat.completions.create(
                model=model_candidate,
                messages=messages,
                temperature=0.2,
                max_tokens=900,
                stream=True,
            )

            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
            return
        except Exception as exc:
            last_error = exc

    if last_error:
        raise last_error


def humanize_answer_error(exc: Exception) -> str:
    message = str(exc)
    if "403 Forbidden" in message and "Inference Providers" in message:
        return (
            "Hugging Face rejected the model request because `HF_TOKEN` does not have permission to call "
            "Inference Providers. Create or edit your Hugging Face token and enable the "
            "`Make calls to Inference Providers` permission, then update `.env` and restart Streamlit."
        )
    return f"Something went wrong while answering: {message}"


def render_sources(retrieved: List[Tuple[Chunk, float]]) -> None:
    with st.expander("Sources used", expanded=False):
        for idx, (chunk, score) in enumerate(retrieved, start=1):
            st.markdown(f"**Source {idx}: `{chunk.path}:{chunk.start_line}-{chunk.end_line}`**")
            st.caption(f"Fusion score: {score:.4f}")
            st.code(chunk.text[:2000], language="")


def ensure_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "repo_index" not in st.session_state:
        st.session_state.repo_index = None
    if "repo_error" not in st.session_state:
        st.session_state.repo_error = None


def reset_chat() -> None:
    st.session_state.messages = []


def main() -> None:
    st.set_page_config(page_title="GitHub RAG", page_icon="GH", layout="wide")
    ensure_state()

    st.title("Chat With a GitHub Repo")
    st.caption("Public repo RAG with GitIngest, local hybrid retrieval, and hosted open-model inference.")

    hf_token = os.getenv("HF_TOKEN")
    github_token = os.getenv("GITHUB_TOKEN")

    with st.sidebar:
        st.header("Repository")
        repo_url = st.text_input(
            "GitHub repo URL",
            placeholder="https://github.com/owner/repo",
            help="Public repos work without a GitHub token. Private repos work when GITHUB_TOKEN is set in .env.",
        )

        embedding_model_name = st.text_input(
            "Embedding model",
            value=DEFAULT_EMBEDDING_MODEL,
            help="Fast default: BAAI/bge-small-en-v1.5. Quality option: Qwen/Qwen3-Embedding-0.6B.",
        )

        model = st.selectbox(
            "Chat model",
            options=CHAT_MODEL_OPTIONS,
            index=CHAT_MODEL_OPTIONS.index(DEFAULT_CHAT_MODEL)
            if DEFAULT_CHAT_MODEL in CHAT_MODEL_OPTIONS
            else 0,
        )

        top_k = st.slider("Retrieved chunks", min_value=3, max_value=10, value=DEFAULT_TOP_K)
        show_sources = st.toggle("Show sources after each answer", value=True)

        load_repo = st.button("Load repository", type="primary", use_container_width=True)
        if st.button("Clear chat", use_container_width=True):
            reset_chat()

    if not hf_token:
        st.warning("Add `HF_TOKEN` to your `.env` file before asking questions. Repo indexing can still be tested.")

    if github_token:
        st.caption("GitHub token detected. Private repos that your token can read are available.")

    if load_repo:
        try:
            normalized_url = validate_github_url(repo_url)
            with st.spinner("Ingesting repo and building the hybrid index..."):
                st.session_state.repo_index = build_repo_index(normalized_url, embedding_model_name)
                st.session_state.repo_error = None
                reset_chat()
            st.success(f"Loaded `{st.session_state.repo_index.repo_name}` with {len(st.session_state.repo_index.chunks)} chunks.")
        except Exception as exc:
            st.session_state.repo_index = None
            st.session_state.repo_error = str(exc)

    if st.session_state.repo_error:
        st.error(st.session_state.repo_error)

    repo_index: Optional[RepoIndex] = st.session_state.repo_index
    if repo_index:
        with st.expander("Loaded repository", expanded=False):
            st.markdown(f"**Repo:** `{repo_index.repo_name}`")
            st.markdown(f"**Chunks:** `{len(repo_index.chunks)}`")
            st.text(repo_index.summary)
            st.code(repo_index.tree[:5000], language="")
    else:
        st.info("Load a public GitHub repository from the sidebar to start.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask about architecture, files, functions, setup, or implementation details...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            if not repo_index:
                answer = "Load a public GitHub repository first, then ask me about it."
                st.warning(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                return

            if not hf_token:
                answer = "Add `HF_TOKEN` to your `.env` file before asking questions with the hosted model."
                st.warning(answer)
                st.session_state.messages.append({"role": "assistant", "content": answer})
                return

            try:
                retrieved = retrieve(repo_index, question, top_k, embedding_model_name)
                context = build_context(repo_index, retrieved)
                client = InferenceClient(provider="auto", token=hf_token, timeout=120)

                placeholder = st.empty()
                answer_parts: List[str] = []
                for token in stream_chat_response(client, model, repo_index, question, context):
                    answer_parts.append(token)
                    placeholder.markdown("".join(answer_parts) + "▌")

                answer = "".join(answer_parts).strip()
                placeholder.markdown(answer or "I do not have enough information in the retrieved context.")
                st.session_state.messages.append({"role": "assistant", "content": answer})

                if show_sources:
                    render_sources(retrieved)
            except Exception as exc:
                message = humanize_answer_error(exc)
                st.error(message)
                st.session_state.messages.append({"role": "assistant", "content": message})


if __name__ == "__main__":
    main()
