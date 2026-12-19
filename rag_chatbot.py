import os
import time
from functools import lru_cache

import faiss
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sentence_transformers import SentenceTransformer

# Load API key and settings from the project-root .env file
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "35000"))
MAX_RETRIES = 2  # Up to 3 total attempts (initial + 2 retries)
BASE_BACKOFF_SECONDS = 2.0
TOTAL_REQUEST_BUDGET_SECONDS = 95.0

RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404})


class GeminiServiceError(Exception):
    """Structured error raised when Gemini API configuration or calls fail."""

    def __init__(self, message, status_code=502):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def get_gemini_model():
    """Read the configured Gemini model ID from environment variables."""
    return (os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()


@lru_cache(maxsize=4)
def _cached_client(api_key, timeout_ms):
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=timeout_ms,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def get_gemini_client(timeout_ms=None):
    """Return a configured Google Gen AI client or raise a clear 503 error."""
    load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()

    if not api_key or api_key == "your_actual_api_key":
        raise GeminiServiceError(
            "Gemini API key is not configured. Set GEMINI_API_KEY in the "
            "project-root .env file and restart the Flask server.",
            status_code=503,
        )

    effective_timeout = int(timeout_ms or GEMINI_TIMEOUT_MS)
    return _cached_client(api_key, effective_timeout)


@lru_cache(maxsize=1)
def get_embedding_model():
    # Prefer locally cached weights first to avoid slow HuggingFace Hub HEAD checks.
    try:
        return SentenceTransformer(
            "sentence-transformers/all-MiniLM-L6-v2",
            local_files_only=True,
        )
    except Exception:
        return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def split_into_chunks(text, chunk_size=900, overlap=150):
    """Split text into concise, overlapping chunks for focused FAISS retrieval."""
    text = " ".join((text or "").split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):
            boundary = max(
                text.rfind(". ", start, end),
                text.rfind("; ", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + chunk_size // 2:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - overlap, start + 1)

    return chunks


def build_document_index(document_text):
    """
    Build an in-memory FAISS index for a single temporary document session.
    Nothing is persisted to disk or database.
    """
    chunks = split_into_chunks(document_text)
    if not chunks:
        return None

    model = get_embedding_model()
    chunk_vectors = model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    index = faiss.IndexFlatIP(chunk_vectors.shape[1])
    index.add(chunk_vectors)

    return {
        "chunks": chunks,
        "index": index,
    }


def retrieve_from_index(rag_index, query, top_k=4):
    """Retrieve the top-k passages from an existing in-memory FAISS index."""
    if not rag_index or not rag_index.get("chunks"):
        return []

    chunks = rag_index["chunks"]
    index = rag_index["index"]
    model = get_embedding_model()

    question_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype("float32")

    k = min(top_k, len(chunks))
    scores, indices = index.search(question_vector, k)

    results = []
    seen_ids = set()
    for score, idx in zip(scores[0], indices[0]):
        int_idx = int(idx)
        if int_idx >= 0 and int_idx not in seen_ids:
            seen_ids.add(int_idx)
            results.append({
                "id": int_idx + 1,
                "text": chunks[int_idx],
                "score": float(score),
            })

    return results


def retrieve_relevant_chunks(document_text, question, top_k=4):
    """Find document passages relevant to the question using FAISS."""
    rag_index = build_document_index(document_text)
    if not rag_index:
        return []
    return retrieve_from_index(rag_index, question, top_k=top_k)


def _build_retrieval_query(question, history):
    """
    Include the previous user question when the current prompt is a short
    follow-up (e.g., 'explain in detail', 'make it shorter', 'what about that?').
    """
    words = question.strip().split()
    if len(words) > 7 or not history:
        return question

    for item in reversed(history):
        if isinstance(item, dict) and str(item.get("role", "")).lower() == "user":
            prev_text = str(item.get("content", "")).strip()
            if prev_text:
                return f"{prev_text}\n{question}"
    return question


def _resolve_max_output_tokens(question):
    lowered = question.lower()
    if any(
        phrase in lowered
        for phrase in ("detail", "elaborate", "comprehensive", "full", "summarize")
    ):
        return 1024
    return 512


def _map_api_error(exc, model_name):
    """Convert a Google Gen AI APIError into an actionable GeminiServiceError."""
    code = getattr(exc, "code", None)
    try:
        code = int(code) if code is not None else 502
    except (TypeError, ValueError):
        code = 502

    if code == 429:
        return GeminiServiceError(
            "Gemini API rate limit or quota exceeded (HTTP 429). "
            "Your question has been preserved. Please wait a moment and try again.",
            status_code=429,
        )
    if code == 400:
        return GeminiServiceError(
            "Gemini rejected the request as invalid (HTTP 400). "
            "Verify GEMINI_MODEL in the backend .env file or shorten your question.",
            status_code=400,
        )
    if code in (401, 403):
        return GeminiServiceError(
            "Gemini API authentication or permission error (HTTP 403). "
            "Verify GEMINI_API_KEY and model access permissions in the backend .env file.",
            status_code=403,
        )
    if code == 404:
        return GeminiServiceError(
            f"The configured Gemini model '{model_name}' was not found (HTTP 404). "
            "Verify GEMINI_MODEL in the project-root .env file.",
            status_code=404,
        )
    if code == 504:
        return GeminiServiceError(
            "Gemini is temporarily unavailable or taking too long to respond (HTTP 504). "
            "Your question has been preserved. Please try again.",
            status_code=504,
        )
    if code in (500, 502, 503):
        return GeminiServiceError(
            f"Gemini is temporarily unavailable (HTTP {code}). "
            "Your question has been preserved. Please try again shortly.",
            status_code=503 if code == 500 else code,
        )

    return GeminiServiceError(
        f"Gemini AI returned an unexpected error (HTTP {code}). Please try again.",
        status_code=502,
    )


def _generate_with_retries(client, model_name, prompt, max_output_tokens=512):
    """
    Call Gemini API with bounded exponential backoff retries for transient
    errors (429, 500, 502, 503, 504), timeouts, and network errors.
    Permanent 4xx errors fail immediately without retry.
    """
    last_error = None
    start_time = time.monotonic()

    for attempt in range(MAX_RETRIES + 1):
        elapsed_before = time.monotonic() - start_time
        remaining_ms = int((TOTAL_REQUEST_BUDGET_SECONDS - elapsed_before) * 1000)
        if remaining_ms < 3000 and last_error is not None:
            raise last_error

        attempt_client = (
            client
            if attempt == 0 or remaining_ms >= GEMINI_TIMEOUT_MS
            else get_gemini_client(timeout_ms=max(3000, min(GEMINI_TIMEOUT_MS, remaining_ms)))
        )

        try:
            return attempt_client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=max_output_tokens,
                ),
            )

        except genai_errors.APIError as exc:
            mapped = _map_api_error(exc, model_name)
            code = getattr(exc, "code", None)
            try:
                code_int = int(code) if code is not None else None
            except (TypeError, ValueError):
                code_int = None

            if code_int in PERMANENT_STATUS_CODES or code_int not in RETRYABLE_STATUS_CODES:
                raise mapped from exc

            delay = BASE_BACKOFF_SECONDS * (2 ** attempt)
            elapsed = time.monotonic() - start_time
            if attempt < MAX_RETRIES and (elapsed + delay + 3.0) < TOTAL_REQUEST_BUDGET_SECONDS:
                time.sleep(delay)
                last_error = mapped
                continue
            raise mapped from exc

        except (TimeoutError, httpx.TimeoutException) as exc:
            mapped = GeminiServiceError(
                "Gemini is temporarily unavailable or taking too long to respond (HTTP 504). "
                "Your question has been preserved. Please try again.",
                status_code=504,
            )
            delay = BASE_BACKOFF_SECONDS * (2 ** attempt)
            elapsed = time.monotonic() - start_time
            if attempt < MAX_RETRIES and (elapsed + delay + 3.0) < TOTAL_REQUEST_BUDGET_SECONDS:
                time.sleep(delay)
                last_error = mapped
                continue
            raise mapped from exc

        except (httpx.RequestError, ConnectionError, OSError) as exc:
            mapped = GeminiServiceError(
                "A network error occurred while contacting Gemini. "
                "Your question has been preserved. Check connectivity and try again.",
                status_code=502,
            )
            delay = BASE_BACKOFF_SECONDS * (2 ** attempt)
            elapsed = time.monotonic() - start_time
            if attempt < MAX_RETRIES and (elapsed + delay + 3.0) < TOTAL_REQUEST_BUDGET_SECONDS:
                time.sleep(delay)
                last_error = mapped
                continue
            raise mapped from exc

    if last_error is not None:
        raise last_error
    raise GeminiServiceError("Gemini AI request failed.", status_code=502)


def answer_question(document_text=None, question="", history=None, rag_index=None):
    """
    Answer a user question using only the most relevant passages retrieved
    via FAISS from the currently uploaded temporary document.
    """
    question = (question or "").strip()

    if not question:
        raise ValueError("Please enter a question.")

    if rag_index is None:
        document_text = (document_text or "").strip()
        if not document_text:
            raise ValueError("Please upload or paste a legal document first.")
        rag_index = build_document_index(document_text)

    if not rag_index or not rag_index.get("chunks"):
        raise ValueError("No readable text was found in the document.")

    retrieval_query = _build_retrieval_query(question, history)
    passages = retrieve_from_index(rag_index, retrieval_query, top_k=4)

    if not passages:
        raise ValueError("No relevant passages were found in the document.")

    # Cap total passage context to keep prompts focused and fast.
    context_blocks = []
    total_chars = 0
    for item in passages:
        block = f"[Passage {item['id']}]\n{item['text']}"
        if context_blocks and total_chars + len(block) > 4000:
            break
        context_blocks.append(block)
        total_chars += len(block)

    context = "\n\n".join(context_blocks)

    history_lines = []
    for item in (history or [])[-6:]:
        if not isinstance(item, dict):
            continue

        role = str(item.get("role", "")).lower()
        content = str(item.get("content", "")).strip()

        if role in ("user", "assistant") and content:
            history_lines.append(f"{role.title()}: {content[:800]}")

    conversation = "\n".join(history_lines) or "(No previous conversation.)"

    prompt = f"""You are a precise legal document question-answering assistant.

RULES:
1. Answer ONLY using facts explicitly supported by the RETRIEVED PASSAGES and RECENT CONVERSATION.
2. NEVER invent legal facts, dates, party names, statutes, judgments, or conclusions.
3. If the answer is unavailable in the passages, state: "The uploaded document does not contain enough information to answer that question."
4. Give a concise, direct answer by default (2-5 sentences or brief bullets), unless the user asks to "explain in detail" or "summarize".
5. Cite supporting passage labels like [Passage 1] inline without repeating passages verbatim.
6. Distinguish party arguments from the court's findings/orders. Do not give legal advice.

RECENT CONVERSATION:
{conversation}

RETRIEVED PASSAGES:
{context}

QUESTION:
{question}"""

    client = get_gemini_client()
    model_name = get_gemini_model()
    max_tokens = _resolve_max_output_tokens(question)
    response = _generate_with_retries(
        client,
        model_name,
        prompt,
        max_output_tokens=max_tokens,
    )

    answer = (getattr(response, "text", None) or "").strip()

    if not answer:
        raise GeminiServiceError(
            "Gemini returned an empty answer. Please try rephrasing your question.",
            status_code=502,
        )

    return {
        "answer": answer,
        "model": model_name,
        "sources": [
            {
                "passage_id": item["id"],
                "text": item["text"],
                "score": round(item["score"], 4),
            }
            for item in passages
        ],
    }
