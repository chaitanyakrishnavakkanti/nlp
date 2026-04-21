# NLP Project

This project includes:

- A FastAPI backend in `backend/`
- A static frontend in `frontend/`
- Hybrid model training scripts in `hybrid_model_training/`

## Recommended Environment

Use the top-level virtual environment at `.venv/`.

The older `backend/venv/` currently points to a machine-specific Python path and should not be relied on unless it is recreated on this machine.

## Recommended Cleanup

Keep the top-level `.venv/` as the single supported development environment.

The repository now treats `backend/venv/` as an unsupported local artifact and ignores it through `.gitignore`.

## Backend Setup

1. Create or activate the top-level virtual environment.
2. Install backend dependencies:

```powershell
.\\.venv\\Scripts\\python.exe -m pip install -r .\\backend\\requirements.txt
```

3. Copy `backend/.env.example` to `backend/.env` and adjust values if needed.

## Ollama Requirement

The live assessment flow depends on a local Ollama server.

Expected defaults:

- `OLLAMA_URL=http://127.0.0.1:11434`
- `OLLAMA_MODEL=gemma:2b`

Before starting the backend, make sure:

1. Ollama is running.
2. The configured model is available locally.

You can verify this with:

```powershell
Invoke-WebRequest -UseBasicParsing http://127.0.0.1:11434/api/tags
```

## Run The Project

Start the backend:

```powershell
Set-Location .\\backend
..\\.venv\\Scripts\\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Start the frontend in another terminal:

```powershell
Set-Location .\\frontend
..\\.venv\\Scripts\\python.exe -m http.server 5500
```

Then open:

- Frontend: `http://127.0.0.1:5500/index.html`
- Backend root: `http://127.0.0.1:8000/`
- Backend health: `http://127.0.0.1:8000/health`

## Training Scripts

The training scripts are separate from the live clinical assistant app.

- `hybrid_model_training/train_hybrid_model.py`
- `hybrid_model_training/train_transformer_hybrid.py`

Run them independently based on your dataset and training requirements.

## Tests

Run backend smoke tests with:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest .\\backend\\tests
```

## Notes

- `backend/models/summarizer.py` loads a Hugging Face model at import time. If you connect it into the backend later, expect model download and memory overhead on first use.
- There is Gemini-related code in `backend/services/rag_api.py`, but the current FastAPI app path does not depend on it.
