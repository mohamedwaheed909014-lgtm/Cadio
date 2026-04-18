import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # Optional for lightweight hosted deployments that use TF-IDF retrieval.
    SentenceTransformer = None

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DOCS_DIR = BASE_DIR / "docs"

OPENAI_DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-5.2")
OPENAI_MODELS = [
    item.strip()
    for item in os.getenv("OPENAI_MODELS", "gpt-5.2,gpt-5-mini,gpt-5,gpt-4.1-mini").split(",")
    if item.strip()
]
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
OLLAMA_GENERATE_TIMEOUT_SEC = int(os.getenv("OLLAMA_GENERATE_TIMEOUT_SEC", "600"))
OLLAMA_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "400"))
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
OLLAMA_CHAT_MODELS = [
    item.strip()
    for item in os.getenv(
        "OLLAMA_CHAT_MODELS",
        "codellama:latest,mistral:7b-instruct,qwen2.5-coder:7b,qwen3:8b",
    ).split(",")
    if item.strip()
]
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "auto").strip().lower()
SENTENCE_MODEL_NAME = os.getenv("SENTENCE_MODEL_NAME", "all-MiniLM-L6-v2")
PREFERRED_OLLAMA_MODELS = [
    "qwen2.5-coder:7b",
    "qwen3:8b",
    "codellama:latest",
    "mistral:7b-instruct",
]

app = FastAPI(title="Mechanical OpenSCAD Copilot")


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    prompt: str
    provider: Literal["ollama", "openai"] = "ollama"
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0.0, le=1.2)
    top_k: int = Field(default=4, ge=1, le=8)
    allow_fallback: bool = True
    history: list[ChatMessage] = Field(default_factory=list)


class Document(BaseModel):
    id: str
    title: str
    text: str


def load_documents() -> list[Document]:
    docs: list[Document] = []
    for path in sorted(DOCS_DIR.glob("*.txt")):
        docs.append(
            Document(
                id=path.stem,
                title=path.stem.replace("_", " ").title(),
                text=path.read_text(encoding="utf-8").strip(),
            )
        )
    return docs


@lru_cache(maxsize=1)
def get_sentence_transformer():
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is not installed in this environment.")
    return SentenceTransformer(SENTENCE_MODEL_NAME, local_files_only=True)


class KnowledgeBase:
    def __init__(self) -> None:
        self.documents = load_documents()
        self._cached_embeddings: np.ndarray | None = None
        self._tfidf_vectorizer: TfidfVectorizer | None = None
        self._tfidf_matrix = None
        self.runtime_backend = EMBEDDING_BACKEND

    @property
    def doc_count(self) -> int:
        return len(self.documents)

    def _embed_with_sentence_transformers(self, texts: list[str]) -> np.ndarray:
        model = get_sentence_transformer()
        return model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def _embed_with_ollama(self, texts: list[str]) -> np.ndarray:
        vectors = []
        for text in texts:
            response = requests.post(
                f"{OLLAMA_BASE_URL}/api/embed",
                json={"model": OLLAMA_EMBED_MODEL, "input": text},
                timeout=60,
            )
            if response.status_code == 404:
                response = requests.post(
                    f"{OLLAMA_BASE_URL}/api/embeddings",
                    json={"model": OLLAMA_EMBED_MODEL, "prompt": text},
                    timeout=60,
                )
            response.raise_for_status()
            payload = response.json()
            embedding = payload.get("embeddings") or payload.get("embedding")
            if isinstance(embedding, list) and embedding and isinstance(embedding[0], list):
                embedding = embedding[0]
            if not embedding:
                raise RuntimeError("Ollama returned an empty embedding.")
            vectors.append(embedding)
        return np.array(vectors, dtype=np.float32)

    def _embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.array([])
        if EMBEDDING_BACKEND == "ollama":
            self.runtime_backend = "ollama"
            return self._embed_with_ollama(texts)
        self.runtime_backend = "sentence-transformers"
        return self._embed_with_sentence_transformers(texts)

    def _ensure_tfidf_matrix(self):
        if self._tfidf_vectorizer is None or self._tfidf_matrix is None:
            self._tfidf_vectorizer = TfidfVectorizer(stop_words="english")
            self._tfidf_matrix = self._tfidf_vectorizer.fit_transform([doc.text for doc in self.documents])
        return self._tfidf_matrix

    def _retrieve_with_tfidf(self, prompt: str, top_k: int) -> list[dict]:
        if not self.documents:
            return []
        doc_matrix = self._ensure_tfidf_matrix()
        query_vector = self._tfidf_vectorizer.transform([prompt])
        scores = cosine_similarity(query_vector, doc_matrix)[0]
        self.runtime_backend = "tfidf-fallback"
        return self._build_hits(scores, top_k)

    def _build_hits(self, scores: np.ndarray, top_k: int) -> list[dict]:
        indices = np.argsort(scores)[::-1][:top_k]
        hits = []
        for index in indices:
            doc = self.documents[index]
            hits.append(
                {
                    "id": doc.id,
                    "title": doc.title,
                    "score": round(float(scores[index]), 4),
                    "excerpt": doc.text[:420],
                    "text": doc.text,
                }
            )
        return hits

    def _ensure_doc_embeddings(self) -> np.ndarray:
        if self._cached_embeddings is None:
            self._cached_embeddings = self._embed([doc.text for doc in self.documents])
        return self._cached_embeddings

    def retrieve(self, prompt: str, top_k: int = 4) -> list[dict]:
        if not self.documents:
            return []
        if EMBEDDING_BACKEND == "tfidf":
            return self._retrieve_with_tfidf(prompt, top_k)
        try:
            query_embedding = self._embed([prompt])[0]
            doc_embeddings = self._ensure_doc_embeddings()
            scores = cosine_similarity([query_embedding], doc_embeddings)[0]
            return self._build_hits(scores, top_k)
        except Exception:
            if EMBEDDING_BACKEND == "ollama":
                raise
            return self._retrieve_with_tfidf(prompt, top_k)


class ModelGateway:
    def __init__(self) -> None:
        self._openai_client: OpenAI | None = None

    def ollama_available(self) -> bool:
        try:
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            response.raise_for_status()
            return True
        except requests.RequestException:
            return False

    def openai_available(self) -> bool:
        return bool(os.getenv("OPENAI_API_KEY"))

    def providers(self) -> list[dict]:
        providers: list[dict] = []
        if OLLAMA_CHAT_MODELS:
            providers.append(
                {
                    "id": "ollama",
                    "label": "Ollama Local",
                    "models": OLLAMA_CHAT_MODELS,
                    "available": self.ollama_available(),
                    "default_model": self.default_model("ollama"),
                }
            )
        providers.append(
            {
                "id": "openai",
                "label": "OpenAI API",
                "models": OPENAI_MODELS or [OPENAI_DEFAULT_MODEL],
                "available": self.openai_available(),
                "default_model": OPENAI_DEFAULT_MODEL,
            }
        )
        return providers

    def default_model(self, provider: str) -> str:
        if provider == "openai":
            return OPENAI_DEFAULT_MODEL if OPENAI_DEFAULT_MODEL in OPENAI_MODELS else (
                OPENAI_MODELS[0] if OPENAI_MODELS else OPENAI_DEFAULT_MODEL
            )
        for candidate in PREFERRED_OLLAMA_MODELS:
            if candidate in OLLAMA_CHAT_MODELS:
                return candidate
        return OLLAMA_CHAT_MODELS[0] if OLLAMA_CHAT_MODELS else ""

    def generate(self, *, provider: str, model: str, prompt: str, temperature: float) -> str:
        if provider == "openai":
            return self._generate_openai(model=model, prompt=prompt, temperature=temperature)
        if provider == "ollama":
            return self._generate_ollama(model=model, prompt=prompt, temperature=temperature)
        raise ValueError(f"Unsupported provider: {provider}")

    def _get_openai_client(self) -> OpenAI:
        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not configured.")
        if self._openai_client is None:
            self._openai_client = OpenAI()
        return self._openai_client

    def _generate_openai(self, *, model: str, prompt: str, temperature: float) -> str:
        client = self._get_openai_client()
        selected_model = model or OPENAI_DEFAULT_MODEL
        request_kwargs = {
            "model": selected_model,
            "input": prompt,
            "temperature": temperature,
        }
        try:
            response = client.responses.create(**request_kwargs)
        except Exception as exc:
            message = str(exc).lower()
            if "unsupported parameter" in message and "temperature" in message:
                request_kwargs.pop("temperature", None)
                response = client.responses.create(**request_kwargs)
            else:
                raise
        output_text = getattr(response, "output_text", "").strip()
        if not output_text:
            raise RuntimeError("OpenAI returned an empty response.")
        return output_text

    def _generate_ollama(self, *, model: str, prompt: str, temperature: float) -> str:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": model or self.default_model("ollama"),
                "prompt": prompt,
                "stream": True,
                "keep_alive": "10m",
                "options": {
                    "temperature": temperature,
                    "num_predict": OLLAMA_MAX_TOKENS,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
            },
            timeout=(10, OLLAMA_GENERATE_TIMEOUT_SEC),
            stream=True,
        )
        response.raise_for_status()

        chunks: list[str] = []
        for raw_line in response.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            payload = json.loads(raw_line)
            if payload.get("error"):
                raise RuntimeError(payload["error"])
            if payload.get("response"):
                chunks.append(payload["response"])

        output_text = "".join(chunks).strip()
        if not output_text:
            raise RuntimeError("Ollama returned an empty response.")
        return output_text


knowledge_base = KnowledgeBase()
model_gateway = ModelGateway()


def build_prompt(user_prompt: str, history: list[ChatMessage], context_hits: list[dict]) -> str:
    context_block = "\n\n".join(
        f"[{item['title']} | score={item['score']}]\n{item['text']}" for item in context_hits
    )
    history_block = "\n".join(
        f"{message.role.upper()}: {message.content.strip()}" for message in history[-6:] if message.content.strip()
    )

    return (
        "You are a senior mechanical design copilot that writes production-style OpenSCAD for mechanical engineers.\n"
        "Your answer must be valid parametric OpenSCAD code only.\n"
        "Follow these rules strictly:\n"
        "1. Use millimeters for all dimensions.\n"
        "2. Put tunable parameters at the top using clear names.\n"
        "3. Prefer one main module and call it once at the end.\n"
        "4. Use only vanilla OpenSCAD syntax unless the user explicitly asks for libraries.\n"
        "5. Keep the model manufacturable and mechanically plausible.\n"
        "6. If the request is ambiguous, choose reasonable defaults and encode them as parameters.\n"
        "7. Do not add Markdown fences, explanations, or prose outside code.\n\n"
        f"Retrieved reference material:\n{context_block or 'No external context available.'}\n\n"
        f"Conversation so far:\n{history_block or 'No previous turns.'}\n\n"
        f"Current user request:\n{user_prompt}\n\n"
        "Return only the final OpenSCAD code."
    )


def extract_scad_code(text: str) -> str:
    fenced_blocks = re.findall(r"```(?:scad)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fenced_blocks:
        candidate = max(fenced_blocks, key=len)
        return candidate.strip()
    return text.strip().replace("```", "")


def validate_scad(code: str) -> list[dict]:
    checks = []
    checks.append(
        {
            "label": "No Markdown fences",
            "passed": "```" not in code,
            "detail": "The response should be raw OpenSCAD, not fenced markdown.",
        }
    )
    checks.append(
        {
            "label": "Balanced braces",
            "passed": code.count("{") == code.count("}"),
            "detail": "Unbalanced braces are a common reason for OpenSCAD parse failures.",
        }
    )
    checks.append(
        {
            "label": "Balanced parentheses",
            "passed": code.count("(") == code.count(")"),
            "detail": "Balanced parentheses usually indicate cleaner module and primitive calls.",
        }
    )
    checks.append(
        {
            "label": "Parametric signal",
            "passed": bool(re.search(r"^\s*[a-zA-Z_]\w*\s*=", code, re.MULTILINE))
            or bool(re.search(r"module\s+\w+\s*\([^)]*=", code)),
            "detail": "A parametric part should expose editable dimensions or module arguments.",
        }
    )
    checks.append(
        {
            "label": "Mechanical modeling primitives",
            "passed": any(
                keyword in code
                for keyword in ["cube(", "cylinder(", "difference()", "union()", "translate(", "rotate("]
            ),
            "detail": "The code should contain at least one expected OpenSCAD modeling primitive.",
        }
    )
    checks.append(
        {
            "label": "Main module present",
            "passed": "module " in code,
            "detail": "Using a named module makes the output easier to reuse and modify.",
        }
    )
    return checks


def should_fallback_to_openai(provider: str, exc: Exception, allow_fallback: bool) -> bool:
    if not allow_fallback or provider != "ollama" or not model_gateway.openai_available():
        return False
    if isinstance(exc, requests.Timeout):
        return True
    if isinstance(exc, requests.ConnectionError):
        return True
    if isinstance(exc, requests.RequestException):
        return True
    message = str(exc).lower()
    return "timed out" in message or "timeout" in message or "connection" in message


def generate_with_optional_fallback(request: ChatRequest, final_prompt: str) -> tuple[str, str, str, list[dict]]:
    provider = request.provider
    model = request.model or model_gateway.default_model(provider)
    attempts: list[dict] = []

    try:
        result = model_gateway.generate(
            provider=provider,
            model=model,
            prompt=final_prompt,
            temperature=request.temperature,
        )
        attempts.append({"provider": provider, "model": model, "status": "success"})
        return result, provider, model, attempts
    except Exception as exc:
        attempts.append({"provider": provider, "model": model, "status": "failed", "detail": str(exc)})
        if not should_fallback_to_openai(provider, exc, request.allow_fallback):
            raise

    fallback_provider = "openai"
    fallback_model = model_gateway.default_model(fallback_provider)
    result = model_gateway.generate(
        provider=fallback_provider,
        model=fallback_model,
        prompt=final_prompt,
        temperature=request.temperature,
    )
    attempts.append(
        {
            "provider": fallback_provider,
            "model": fallback_model,
            "status": "success",
            "reason": "Automatic fallback after Ollama failure.",
        }
    )
    return result, fallback_provider, fallback_model, attempts


@app.get("/api/status")
def status() -> dict:
    if knowledge_base.runtime_backend == "ollama":
        embedding_model = OLLAMA_EMBED_MODEL
    elif knowledge_base.runtime_backend == "tfidf-fallback":
        embedding_model = "scikit-learn-tfidf"
    elif knowledge_base.runtime_backend == "auto":
        embedding_model = "pending-first-query"
    else:
        embedding_model = SENTENCE_MODEL_NAME

    return {
        "status": "ok",
        "documents": knowledge_base.doc_count,
        "embedding_backend": knowledge_base.runtime_backend,
        "requested_embedding_backend": EMBEDDING_BACKEND,
        "embedding_model": embedding_model,
        "ollama_generate_timeout_sec": OLLAMA_GENERATE_TIMEOUT_SEC,
        "ollama_max_tokens": OLLAMA_MAX_TOKENS,
        "ollama_num_ctx": OLLAMA_NUM_CTX,
        "ollama_available": model_gateway.ollama_available(),
        "openai_available": model_gateway.openai_available(),
    }


@app.get("/api/models")
def list_models() -> dict:
    default_provider = "openai" if model_gateway.openai_available() else "ollama"
    return {
        "providers": model_gateway.providers(),
        "defaults": {
            "provider": default_provider,
            "ollama_model": model_gateway.default_model("ollama"),
            "openai_model": OPENAI_DEFAULT_MODEL,
        },
    }


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict:
    prompt_text = request.prompt.strip()
    if not prompt_text:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty.")

    provider = request.provider
    model = request.model or model_gateway.default_model(provider)
    if not model:
        raise HTTPException(status_code=400, detail=f"No model configured for provider '{provider}'.")

    try:
        retrieved = knowledge_base.retrieve(prompt_text, top_k=request.top_k)
        final_prompt = build_prompt(prompt_text, request.history, retrieved)
        raw_result, actual_provider, actual_model, attempts = generate_with_optional_fallback(request, final_prompt)
        result = extract_scad_code(raw_result)
        validation = validate_scad(result)
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=f"Model or embedding service error: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {
        "result": result,
        "provider": actual_provider,
        "model": actual_model,
        "requested_provider": provider,
        "requested_model": model,
        "used_fallback": actual_provider != provider or actual_model != model,
        "attempts": attempts,
        "retrieved": [{k: v for k, v in item.items() if k != "text"} for item in retrieved],
        "validation": validation,
    }


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
