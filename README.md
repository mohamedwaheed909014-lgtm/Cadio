---
title: Mechanical OpenSCAD Copilot
emoji: ⚙️
colorFrom: blue
colorTo: yellow
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
short_description: Generate parametric OpenSCAD parts with RAG and OpenAI.
---

# Mechanical OpenSCAD Copilot

A stronger bachelor-project starter for an AI assistant that helps mechanical engineers generate valid, parametric OpenSCAD code with retrieval-augmented generation and selectable LLM providers.

## What this prototype does

- Generates parametric OpenSCAD for mechanical parts
- Supports model selection between `Ollama` and `OpenAI`
- Uses local RAG notes for OpenSCAD syntax and mechanical design patterns
- Includes a more polished UI with model controls, references, validation signals, copy, and download
- Keeps the architecture simple enough to explain in a graduation project report

## Permanent public deployment

This repo is now prepared for Hugging Face Spaces as a Docker Space.

What to set in your Space settings:

- Secret: `OPENAI_API_KEY`

What the hosted Space will use:

- Docker SDK
- Public URL on Hugging Face Spaces
- OpenAI for generation
- TF-IDF retrieval by default, so the hosted app does not depend on local Ollama or local embedding weights

### Deploy from this machine

1. Create a Hugging Face access token with write access, then set it locally:

```powershell
$env:HF_TOKEN = "hf_your_token_here"
```

2. Deploy in one command:

```powershell
.\deploy-to-hf-space.ps1 YOUR_USERNAME/mechanical-openscad-copilot
```

After the build finishes, your permanent public URL will be:

```text
https://huggingface.co/spaces/YOUR_USERNAME/mechanical-openscad-copilot
```

## Suggested project framing

You can present this system as a mechanical-design copilot with four layers:

1. User interface for mechanical prompt entry and model selection
2. Retrieval layer that injects OpenSCAD and mechanical design knowledge
3. LLM generation layer using OpenAI or local Ollama models
4. Post-processing layer that extracts raw OpenSCAD and performs basic validity checks

## Quickstart

1. Open a terminal in `mistral-openscad-chat/backend`
2. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Optional environment variables:

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-4.1-mini"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_CHAT_MODELS = "codellama:latest,mistral:7b-instruct,qwen2.5-coder:7b,qwen3:8b"
$env:EMBEDDING_BACKEND = "auto"
```

If you want to use your local `nomic-embed-text:latest` embedding model through Ollama:

```powershell
$env:EMBEDDING_BACKEND = "ollama"
$env:OLLAMA_EMBED_MODEL = "nomic-embed-text:latest"
```

If the sentence-transformer embedding model is not cached yet, the app automatically falls back to a TF-IDF retriever so the demo can still run offline.

5. Run the app:

```powershell
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

6. Open `http://localhost:8000`

## API overview

- `GET /api/status` returns health, RAG document count, and embedding backend
- `GET /api/models` returns available providers and model lists
- `POST /api/chat` generates OpenSCAD using retrieval context and the selected model

## Good demo scenarios

- Pillow block bearing housing
- Motor mounting bracket with slots
- Shaft coupler with clamping screws
- Gearbox enclosure plate
- Lead screw nut carriage holder

## Next improvements for the final bachelor project

- Add OpenSCAD rendering preview and STL export
- Store full chat sessions and generated parts
- Add a stronger syntax validator by calling OpenSCAD CLI
- Expand the knowledge base with standard parts, tolerances, bearings, gears, and fasteners
- Add evaluation metrics for code validity and engineering usefulness
