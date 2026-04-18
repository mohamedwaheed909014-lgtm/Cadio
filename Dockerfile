FROM python:3.11-slim

RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_BACKEND=tfidf \
    OLLAMA_CHAT_MODELS=

WORKDIR $HOME/app

COPY --chown=user backend/requirements-spaces.txt backend/requirements-spaces.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r backend/requirements-spaces.txt

COPY --chown=user backend backend
COPY --chown=user frontend frontend
COPY --chown=user README.md README.md

EXPOSE 7860

CMD ["python", "-m", "uvicorn", "app:app", "--app-dir", "backend", "--host", "0.0.0.0", "--port", "7860"]
