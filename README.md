# Mechanical OpenSCAD Copilot

A bachelor-project application for generating parametric OpenSCAD code for mechanical parts using retrieval-augmented generation and selectable LLM providers.

## System Architecture

The project can be presented as four connected layers:

1. **UI Layer**
   The frontend lets the user write a mechanical design prompt, choose the model provider, choose the generation model, and control the knowledge files used by the system.

2. **Retrieval Layer**
   The backend retrieves relevant OpenSCAD knowledge and mechanical design knowledge from the local RAG documents. These files contain design rules, part-family references, and OpenSCAD guidance that are injected into the generation request.

3. **LLM Generation Layer**
   The generation layer sends the structured prompt and retrieved context to either:
   - OpenAI models through the API
   - Local Ollama models running on the same machine

4. **Post-Processing and Validity Checks**
   After generation, the system extracts the OpenSCAD output, applies validity checks, and returns references and validation signals to the user.

## Main Features

- Mechanical prompt input with model selection
- Support for OpenAI and local Ollama models
- RAG with curated mechanical and OpenSCAD reference files
- Parametric OpenSCAD generation
- Retrieved-reference display in the interface
- Post-generation checks for output quality and structure
- Copy and download support for generated `.scad` files

## Project Structure

- [frontend/index.html](D:/Projects/CADIES-github-clean/frontend/index.html)  
  Main interface layout

- [frontend/main.js](D:/Projects/CADIES-github-clean/frontend/main.js)  
  Frontend logic, API calls, provider/model handling, and UI updates

- [frontend/styles.css](D:/Projects/CADIES-github-clean/frontend/styles.css)  
  Visual styling and layout

- [backend/app.py](D:/Projects/CADIES-github-clean/backend/app.py)  
  FastAPI backend, retrieval logic, model routing, and validation

- [backend/docs](D:/Projects/CADIES-github-clean/backend/docs)  
  Curated RAG files for mechanical parts and OpenSCAD guidance

## Setup Rules

1. Use Python 3.10 or newer.
2. Keep Ollama running locally if you want to use local models.
3. Keep the RAG files inside [backend/docs](D:/Projects/CADIES-github-clean/backend/docs).
4. Set `OPENAI_API_KEY` only if you want OpenAI generation.
5. Use the backend from the `backend` folder and serve the frontend through FastAPI.

## Local Setup

1. Open a terminal in:

```powershell
cd D:\Projects\CADIES-github-clean\backend
```

2. Create and activate the virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Optional environment setup:

```powershell
$env:OPENAI_API_KEY = "your-key"
$env:OPENAI_MODEL = "gpt-5.2"
$env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
$env:OLLAMA_CHAT_MODELS = "qwen2.5-coder:7b,codellama:latest,mistral:7b-instruct"
$env:EMBEDDING_BACKEND = "auto"
```

5. Run the backend:

```powershell
uvicorn app:app --host 127.0.0.1 --port 8002
```

6. Open the app in the browser:

```text
http://127.0.0.1:8002
```

## Ollama Usage

To use local models, make sure Ollama is installed and running, then verify the models with:

```powershell
ollama list
```

The app can use local generation models such as:

- `qwen2.5-coder:7b`
- `mistral:7b-instruct`
- `codellama:latest`

## RAG Configuration

The project is intended to run with the curated RAG files only.  
The active knowledge base is stored in:

- [backend/docs](D:/Projects/CADIES-github-clean/backend/docs)

This setup is meant to keep the retrieval layer cleaner and more focused for mechanical part generation.

## Public Access from the Local Machine

If you want the app to be reachable through a public link while still using local Ollama models, you can run the local backend and expose it through Cloudflare Tunnel.

Helper scripts:

- [start-local-app.ps1](D:/Projects/CADIES-github-clean/start-local-app.ps1)
- [start-public-tunnel.ps1](D:/Projects/CADIES-github-clean/start-public-tunnel.ps1)
- [install-cloudflared.ps1](D:/Projects/CADIES-github-clean/install-cloudflared.ps1)

Run:

```powershell
cd D:\Projects\CADIES-github-clean
.\start-local-app.ps1
```

Then in another terminal:

```powershell
cd D:\Projects\CADIES-github-clean
.\start-public-tunnel.ps1
```

This gives a public URL while the app still uses the Ollama models installed on the same local machine.
